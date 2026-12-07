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

CODE_SHA256 = "ba8f0a9147536efdba1e01de487a39fde6af19c941ba65ffbdc72420dab9b17c"
TRAITS = (("isi", "Skor_Isi", 0, 4), ("organisasi", "Skor_Organisasi", 0, 2), ("kebahasaan", "Skor_Tata_Bahasa", 0, 2), ("mekanik", "Skor_Mekanik", 0, 2))
OUTPUT_NAMES = ["isi", "organisasi", "kebahasaan", "mekanik"]
JOINT_MIN = np.zeros(4, dtype=np.float32)
JOINT_SPAN = np.array([4, 2, 2, 2], dtype=np.float32)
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
BASE_CONFIG = {'scenario': 'S3',
 'candidate': 'E48_00_control',
 'seed': 42,
 'epochs': 25,
 'early_stopping_patience': 5,
 'effective_batch': 8,
 'micro_batch': 1,
 's3_encoder_lr': 5e-06,
 'encoder_lr': 5e-06,
 'projection_lr': 0.0001,
 'head_lr': 0.0001,
 's3_mlp_lr': 0.0001,
 's3_layers_lr': 0.0001,
 'weight_decay': 0.01,
 'warmup_ratio': 0.1,
 'gradient_clip': 1.0,
 'dropout': 0.1,
 's3_mlp_dropout': 0.2,
 'organization_loss_ratio': 1.2,
 'ema_maximum_decay': 0.99,
 'ema_offset': 10,
 'inference_weights': 'ema',
 'roberta': {'checkpoint': 'flax-community/indonesian-roberta-base',
             'revision': 'cc5ecee7de8532880ad08d802292a6f42865bc83'},
 'bge': {'checkpoint': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181'},
 'roberta_max_length': 512,
 'roberta_overlap': 128,
 'bge_max_length': 1024,
 'bge_overlap': 128,
 'bge_batch': 4,
 'input_format': 'single_sequence',
 'input_policy': 'three_texts_all_scenarios_v1',
 'device': 'auto',
 'scalar_mix_layers': 4,
 'scalar_mix_gamma_initial': 1.0,
 'fusion_layer_norm': True,
 's3_fusion': 'concat',
 'trait_hidden': 256,
 'output_parameterization': 'four_independent_linear_scores',
 'architecture_variant': 1}
BASELINE_HISTORY = []
BASE_CONFIG.update(input_policy="question_reference_answer_full_windows_v1", input_format="single_sequence")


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
        "input_order": "Soal + Kunci jawaban + Jawaban siswa",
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
    print("Urutan input: soal → kunci → jawaban siswa.")
    print("RoBERTa memakai tokenizer sendiri; BGE memakai tokenizer BGE.")
    print("Contoh:", len(mapping), "window; token:", tuple(windows["input_ids"].shape))
    print("Token tidak tercakup:", details[0]["all_tokens_uncovered"])




def bge_features(bundle, cfg, output):
    print(
        "BGE frozen: hidden states dibaca saat forward; ScalarMix/attention di atasnya dilatih.",
        flush=True,
    )
    dump(
        Path(output) / "bge_encoding.json",
        {
            "mode": "frozen_online_hidden_states",
            "model": cfg["bge"],
            "rubric_in_encoder": False,
        },
    )
    return None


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
    if (
        prediction.shape != targets.shape
        or prediction.ndim != 2
        or prediction.shape[1] != 4
    ):
        raise ValueError("Prediksi dan target harus [batch,4].")
    loss = (prediction.float() - targets).square().mean()
    return loss, loss


def selection_score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] < 4:
        raise ValueError("Pemilihan epoch memerlukan empat prediksi trait.")
    error = (actual[:, :4] - predicted[:, :4]) / SCORE_SPAN
    return float(np.sqrt(np.mean(error**2)))


def category_values(values, low, high):
    cats = np.arange(low, high + 1)
    return cats[np.abs(np.clip(values, low, high)[:, None] - cats).argmin(1)]




def four_metrics(actual, predicted, low, high):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    categories = category_values(predicted, low, high)
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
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
        "RMSE Normalisasi": rmse / (high - low),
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
        print("Checkpoint selesai dimuat; training dilewati:", folder.name, flush=True)
        return (p, record["info"])
    state, prediction, info = train_joint(
        bundle, training, validation, bge, cfg, rubric, epochs, seed
    )
    names = []
    online = info.pop("online_last")
    np.savez_compressed(folder / "train_online_last.npz", **online)
    names.append("train_online_last.npz")
    if validation is None:
        save_checkpoint_atomic(
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": "ema"},
            folder / "model_final_refit.pt",
        )
        names.append("model_final_refit.pt")
    else:
        save_checkpoint_atomic(
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": "ema", "best_epoch": info["best_epoch"]},
            folder / "model_fold_terbaik.pt",
        )
        names.append("model_fold_terbaik.pt")
        np.savez_compressed(folder / "validation.npz", prediction=prediction)
        names.append("validation.npz")
    dump(
        marker,
        {"contract": contract, "files": {n: digest(folder / n) for n in names}, "info": info},
    )
    print("Checkpoint tersimpan:", folder, flush=True)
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
    return bundle.y[np.asarray(indices, dtype=int)].astype(np.float32)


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
        sums = np.zeros(2, dtype=float)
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
                    loss, tl = joint_loss(pred, target, raw, cfg, org_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("Loss nonfinite; training dihentikan.")
                online_parts.append(pred.detach().float().cpu().numpy() * JOINT_SPAN + JOINT_MIN)
                online_ids.extend(micro)
                scaler.scale(loss * len(micro) / len(ids)).backward()
                sums += np.array([loss.item(), tl.item()]) * len(micro)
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
        row["lmf_alpha"] = float(model.fusion.alpha.detach().cpu()) if hasattr(model, "fusion") else None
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
        "lmf_alpha_inference": float(ema.model.fusion.alpha.detach().cpu()) if hasattr(ema.model, "fusion") else None,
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
    if prediction.shape != (len(indices), 4) or not np.isfinite(prediction).all():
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
        if prediction.shape != (len(indices), 4) or not np.isfinite(prediction).all():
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
    label = "RMSE normalisasi" if kind == "RMSE" else kind
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="850"><rect width="1100" height="850" fill="#f6f9f7"/>',
        f'<text x="30" y="30" font-size="18">{label} — Latih saat training (hijau), validasi (biru)</text>',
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
        all_values = [get_value(h, validation) for h in hist for validation in [False, True]]
        finite_values = [float(v) for v in all_values if v is not None and math.isfinite(v)]
        upper = 1.0 if kind in ["Pearson", "QWK", "Gwet AC2"] else max(finite_values + [0.1]) * 1.05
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
            "order": ["question", "reference", "answer"],
            "rubric_in_encoder": False,
            "rubric_standalone_encoder_calls": 0,
            "encoder_paths": (
                ["roberta"]
                if cfg["scenario"] == "S1"
                else ["bge"] if cfg["scenario"] == "S2" else ["roberta", "bge"]
            ),
            "pooling": "mean window CLS and mean attended answer context, per trait",
            "output_count": 4,
            "BGE_encoding_mode": cfg["BGE_encoding_mode"],
            "fusion": cfg["s3_fusion"] if cfg["scenario"] == "S3" else "tidak dipakai",
            "labels": "teacher scores are supervised targets, never encoder inputs",
        },
    )


def export_report(
    bundle, split, bge, rubric, cfg, result, refit, train_final, test_prediction, output
):
    check_report_inputs(split, cfg, result, train_final, test_prediction, output)
    output = Path(output)
    folder = output / "reports"
    folder.mkdir(exist_ok=True)
    (
        summaries,
        metrics,
        counts,
        frames,
        per_question,
        distributions,
        confusions,
        outside,
    ) = ([] for _ in range(8))
    for stage, indices, prediction in [
        ("OOF", result["indices"], result["prediction"]),
        ("TEST", split["test"], test_prediction),
        ("TRAIN_MODEL_FINAL", split["development"], train_final),
    ]:
        actual = raw_joint_targets(bundle, indices)
        frame = frame_predictions(bundle, indices, prediction, stage)
        frame["Jumlah skor guru"] = actual.sum(1)
        frames.append(frame)
        table = evaluation_table(actual, prediction)
        table.insert(0, "Tahap", stage)
        metrics.append(table)
        summaries.append(
            {
                "Tahap": stage,
                **{
                    key: float(table[key].mean()) if table[key].notna().all() else None
                    for key in [*METRICS, "RMSE Normalisasi"]
                },
            }
        )
        n = len(indices)
        correct = int(frame["Jumlah_trait_benar"].sum())
        jointly = int(frame["Empat_trait_benar"].sum())
        counts.append(
            {
                "Tahap": stage,
                "Jumlah jawaban": n,
                "Jumlah skor trait": 4 * n,
                "Skor trait benar": correct,
                "Skor trait salah": 4 * n - correct,
                "Skor trait benar (%)": 100 * correct / (4 * n),
                "Jawaban semua trait benar": jointly,
                "Semua trait benar (%)": 100 * jointly / n,
            }
        )
        dist, conf = category_diagnostics(actual, prediction)
        for value, target in [(dist, distributions), (conf, confusions)]:
            value.insert(0, "Tahap", stage)
            target.append(value)
        for j, (name, _, low, high) in enumerate(TRAITS):
            outside.append(
                {
                    "Tahap": stage,
                    "Dimensi": name.capitalize(),
                    "Jumlah jawaban": n,
                    "Prediksi di bawah batas": int((prediction[:, j] < low).sum()),
                    "Prediksi di atas batas": int((prediction[:, j] > high).sum()),
                    "Prediksi minimum": float(prediction[:, j].min()),
                    "Prediksi maksimum": float(prediction[:, j].max()),
                }
            )
        for question in sorted(frame.No_Soal.unique(), key=int):
            positions = np.flatnonzero(frame.No_Soal.to_numpy() == question)
            for row in evaluation_table(
                actual[positions], prediction[positions]
            ).to_dict("records"):
                per_question.append(
                    {
                        "Tahap": stage,
                        "Soal": question,
                        "Jumlah jawaban": len(positions),
                        **row,
                    }
                )
    all_predictions = pd.concat(frames[:2], ignore_index=True)
    tables04 = {
        "Cara Baca": reading_guide(),
        "Ringkasan": readable_frame(pd.DataFrame(summaries)).assign(
            Trait="Rata-rata 4 trait"
        ),
        "Metrik per Trait": readable_frame(pd.concat(metrics, ignore_index=True)),
        "Prediksi Validasi": readable_frame(frames[0]),
        "Prediksi Uji": readable_frame(frames[1]),
        "Prediksi Data Latih": readable_frame(frames[2]),
        "Semua Jawaban": readable_frame(all_predictions),
        "Benar dan Salah": readable_frame(pd.DataFrame(counts)),
        "Hasil per Soal": readable_frame(pd.DataFrame(per_question)),
        "Distribusi Skor": readable_frame(pd.concat(distributions, ignore_index=True)),
        "Matriks Kesalahan": readable_frame(pd.concat(confusions, ignore_index=True)),
        "Di Luar Rentang": readable_frame(pd.DataFrame(outside)),
        "Pembanding Mayoritas dan Mean": readable_frame(
            majority_baseline(bundle, split, result)
        ),
    }
    folds, histories, train_metrics, valid_metrics, cv_rows = [], [], [], [], []
    for f in result["folds"]:
        info = f["info"]
        folds.append(
            {
                "Tahap": "CV",
                "Fold": f["fold"],
                "Best epoch": info["best_epoch"],
                "Epoch dijalankan": info["epochs_completed"],
                "Jumlah latih": len(info["training_indices"]),
                "Jumlah validasi": len(f["indices"]),
                "Jumlah uji": len(split["test"]),
                "Durasi (menit)": info["seconds"] / 60,
                "Alpha LMF bobot terpilih": info.get("lmf_alpha_inference"),
            }
        )
        table = evaluation_table(
            raw_joint_targets(bundle, f["indices"]), f["prediction"]
        )
        for row in table.to_dict("records"):
            cv_rows.append({"Fold": f["fold"], **row})
        for h in info["history"]:
            histories.append(history_report_row(h, "CV", f["fold"]))
            train_metrics += [
                {"Fold": f["fold"], "Epoch": h["epoch"], **r}
                for r in h["train_metrics"]
            ]
            valid_metrics += [
                {"Fold": f["fold"], "Epoch": h["epoch"], **r}
                for r in h["validation_metrics"]
            ]
    cv = pd.DataFrame(cv_rows)
    statistics = []
    for trait, group in cv.groupby("Dimensi", sort=False):
        for metric in [*METRICS, "RMSE Normalisasi"]:
            statistics.append(
                {
                    "Trait": trait,
                    "Metrik": metric,
                    "Rata-rata": group[metric].mean(),
                    "SD": group[metric].std(ddof=1),
                    "Jumlah fold terdefinisi": int(group[metric].notna().sum()),
                }
            )
    for metric in [*METRICS, "RMSE Normalisasi"]:
        macro = [
            group[metric].mean() if group[metric].notna().all() else np.nan
            for _, group in cv.groupby("Fold")
        ]
        statistics.append(
            {
                "Trait": "Rata-rata 4 trait",
                "Metrik": metric,
                "Rata-rata": float(np.mean(macro)),
                "SD": float(np.std(macro, ddof=1)),
                "Jumlah fold terdefinisi": int(np.isfinite(macro).sum()),
            }
        )
    folds.append(
        {
            "Tahap": "Refit",
            "Fold": None,
            "Best epoch": None,
            "Epoch refit": result["refit_epochs"],
            "Epoch dijalankan": refit["epochs_completed"],
            "Jumlah latih": len(split["development"]),
            "Jumlah validasi": 0,
            "Jumlah uji": len(split["test"]),
            "Durasi (menit)": refit["seconds"] / 60,
            "Alpha LMF bobot terpilih": refit.get("lmf_alpha_inference"),
        }
    )
    split_rows = []
    for stage, indices in [
        ("Development", split["development"]),
        ("Uji", split["test"]),
    ]:
        split_rows += [
            {
                "Tahap": stage,
                "ID jawaban": bundle.rows[int(i)]["row_id"],
                "Kelompok": int(bundle.groups[int(i)]),
            }
            for i in indices
        ]
    tables05 = {
        "Cara Baca": reading_guide(),
        "Ringkasan Pelatihan": pd.DataFrame(folds),
        "CV Rata-rata dan SD": pd.DataFrame(statistics),
        "Riwayat CV": pd.DataFrame(histories),
        "Riwayat Refit": pd.DataFrame(
            [history_report_row(h, "Refit", None) for h in refit["history"]]
        ),
        "Metrik Latih per Epoch": readable_frame(pd.DataFrame(train_metrics)),
        "Metrik Validasi per Epoch": readable_frame(pd.DataFrame(valid_metrics)),
        "Pengaturan": concise_settings(cfg),
        "Konfigurasi Lengkap": pd.DataFrame(
            [{"Pengaturan": k, "Nilai": v} for k, v in cfg.items()]
        ),
        "Skenario": scenario_settings_table(cfg),
        "Pembagian Data": pd.DataFrame(split_rows),
        "Rubrik": pd.DataFrame(
            [
                {"Trait": n.capitalize(), "Deskriptor acuan": cfg["rubric_texts"][n]}
                for n, *_ in TRAITS
            ]
        ),
        "Data dan Rubrik": label_references(),
        "Pemilihan Model": pd.DataFrame(
            [json.loads((output / "selection_locked.json").read_text())]
        ),
        "Riwayat Uji": pd.DataFrame([json.loads((output / "test.json").read_text())]),
    }
    write_workbook(folder / "04_Prediksi_dan_Evaluasi.xlsx", tables04)
    write_workbook(folder / "05_Riwayat_Pelatihan.xlsx", tables05)
    for kind in ["RMSE", "Loss", "Pearson", "QWK", "Gwet AC2"]:
        curve_svg(
            result, refit, folder / ("Kurva_" + kind.replace(" ", "_") + ".svg"), kind
        )
    dump(
        folder / "summary.json",
        {
            "metrics": summaries,
            "counts": counts,
            "code": CODE_SHA256,
            "output_count": 4,
            "total_score_is_sum_only": True,
        },
    )
    dump(folder / "configuration.json", cfg)
    dump(folder / "split.json", split)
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
            output / f"fold_{i}" / "complete.json",
            folder / f"cv_fold_{i}_complete.json",
        )
    shutil.copyfile(output / "refit" / "complete.json", folder / "refit_complete.json")
    shutil.copyfile(
        output / "refit" / "train_online_last.npz", folder / "train_online_last.npz"
    )
    save_joint_input_audit(cfg, output, folder)
    files = [
        p for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"
    ]
    dump(
        folder / "manifest.json",
        {
            "code": CODE_SHA256,
            "files": [
                {"file": p.name, "bytes": p.stat().st_size, "sha256": digest(p)}
                for p in files
            ],
        },
    )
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
    buckets = {"roberta": [], "head": [], "lmf_alpha": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            key = (
                "roberta"
                if name.startswith("roberta.")
                else "lmf_alpha" if name == "fusion.alpha" else "head"
            )
            buckets[key].append(parameter)
    groups = [
        {
            "name": name,
            "params": params,
            "lr": cfg["encoder_lr"] if name == "roberta" else cfg["head_lr"],
            "weight_decay": 0.0 if name == "lmf_alpha" else cfg["weight_decay"],
        }
        for name, params in buckets.items()
        if params
    ]
    included = [id(p) for g in groups for p in g["params"]]
    if len(included) != len(set(included)) or set(included) != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise ValueError("Parameter optimizer tidak lengkap atau duplikat.")
    return groups


def configure_scenario(shared, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Skenario harus S1, S2, atau S3.")
    variant = int(shared["architecture_variant"])
    if variant not in (1, 2):
        raise ValueError("Kode harus 1 atau 2.")
    cfg = {**shared, "scenario": scenario}
    cfg.update(
        candidate=f"kode{variant}_{scenario}_empat_trait_linear",
        encoder_lr=5e-6,
        s3_encoder_lr=5e-6,
        head_lr=1e-4,
        projection_lr=1e-4,
        s3_mlp_lr=1e-4,
        s3_layers_lr=1e-4,
        weight_decay=0.03,
        warmup_ratio=0.10,
        organization_loss_ratio=1.0,
        simple_hidden=256,
        simple_dropout=0.30,
        s3_mlp_dropout=0.30,
        scalar_mix_layers=4,
        scalar_mix_gamma_initial=1.0,
        input_policy="question_reference_answer_full_windows_v1",
        input_format="single_sequence",
        rubric_in_encoder=False,
        rubric_encoder="Tidak ada; rubrik hanya acuan kategori dan laporan",
        parent_recipe="four_linear_heads_mean_pool_scalar_attention_v1",
        training_parameter_source="fixed_encoder_5e-6_head_1e-4",
        output_parameterization="four_independent_linear_scores",
        attention_policy="prompt_all_traits_both_paths_then_intertrait_256",
        BGE_encoding_mode="frozen_online_hidden_states",
        s3_fusion="concat" if variant == 1 else "concat_plus_residual_lmf",
        lmf_rank=4,
        lmf_alpha_initial=0.0,
        lmf_dropout=0.30,
        loss_policy="uniform_MSE_four_traits_only",
        metric_policy="raw_per_trait_then_macro_four",
        seed=42,
    )
    return cfg


def scenario_settings_table(shared):
    variant = int(shared["architecture_variant"])
    rows = []
    for scenario in SCENARIOS:
        width = 768 if scenario == "S1" else 1024
        path = {
            "S1": "RoBERTa768",
            "S2": "BGE frozen1024",
            "S3": "RoBERTa768 + BGE frozen1024→256",
        }[scenario]
        fusion = (
            ""
            if scenario != "S3"
            else (
                " → concat1024" if variant == 1 else " → concat1024 + alpha×LMF(rank4)"
            )
        )
        rows.append(
            {
                "Skenario": scenario,
                "Arsitektur": path
                + fusion
                + f"; ScalarMix/prompt semua trait; mean antarwindow; empat MLP {width}–256–1 + intertrait; output linear",
                "Encoder dilatih": (
                    "Tidak ada; modul di atas BGE dilatih"
                    if scenario == "S2"
                    else "RoBERTa"
                ),
                "Input": "Soal, kunci jawaban, jawaban siswa",
            }
        )
    return pd.DataFrame(rows)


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
            (
                "Target",
                "Empat trait saja: Isi, Organisasi, Kebahasaan dan Mekanik. Tidak ada head/loss skor total.",
            ),
            (
                "RMSE",
                "Galat pada skala rubrik asli (poin), dari prediksi kontinu tanpa clipping/pembulatan.",
            ),
            (
                "RMSE Normalisasi",
                "RMSE dibagi rentang trait: Isi4, lainnya2; terpisah dari RMSE poin.",
            ),
            (
                "Rata-rata empat trait",
                "Rata-rata aritmetika empat metrik per dimensi; bukan metrik dari penjumlahan skor atau flatten label.",
            ),
            (
                "OOF",
                "Prediksi validasi lima fold digabung per trait, lalu metrik per trait dan macro dihitung ulang.",
            ),
            (
                "CV rata-rata dan SD",
                "Ringkasan metrik per fold, bukan metrik pooled OOF.",
            ),
            (
                "Best epoch",
                "Minimum pooled RMSE normalisasi empat trait pada validasi EMA; refit ceil median lima best epoch.",
            ),
            (
                "Uji",
                "Data uji tidak memilih epoch. Holdout historis sudah pernah diamati; eksperimen lanjutan bersifat eksploratif.",
            ),
            (
                "Kategori",
                "Isi0–4, lainnya0–2. Kategori prediksi=skor terdekat setelah clip salinan; tie memilih skor lebih rendah.",
            ),
            (
                "Nilai minus",
                "Prediksi linear/Pearson/QWK/AC2 boleh negatif. RMSE tidak negatif. Prediksi di luar rubrik tetap masuk RMSE/Pearson.",
            ),
            (
                "Skor total",
                "Hanya penjumlahan empat skor di laporan; tidak dilatih dan tidak memiliki metrik utama tersendiri.",
            ),
            (
                "Rubrik",
                "Deskriptor hanya acuan kategori/laporan; tidak masuk tokenizer atau encoder.",
            ),
            (
                "Progres",
                "Pada Colab checkpoint langsung di Drive setelah tiap fold selesai. Reconnect dan RunAll notebook sama akan memuat fit selesai; fold terputus diulang. Tidak resume optimizer tengah epoch.",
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
        "RMSE": "RMSE (poin)",
        "Jumlah_trait_benar": "Jumlah trait benar",
        "Empat_trait_benar": "Semua trait benar",
        "subtotal_jumlah_trait": "Jumlah prediksi 4 trait",
        "Durasi detik": "Durasi (detik)",
    }
    for name, *_ in TRAITS:
        return frame.rename(columns=names)


def readable_tables(path, tables):
    return tables

def concise_settings(cfg):
    keys = [
        "scenario",
        "s3_fusion",
        "seed",
        "epochs",
        "early_stopping_patience",
        "effective_batch",
        "micro_batch",
        "encoder_lr",
        "head_lr",
        "weight_decay",
        "warmup_ratio",
        "simple_hidden",
        "simple_dropout",
        "scalar_mix_layers",
        "lmf_rank",
        "lmf_alpha_initial",
        "lmf_dropout",
        "loss_policy",
    ]
    return pd.DataFrame(
        [
            {"Pengaturan": k, "Nilai": cfg[k] if k in cfg else "tidak dipakai"}
            for k in keys
        ]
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

def category_diagnostics(actual, prediction):
    """Baca kategori model/guru serta pembanding mayoritas tanpa training tambahan."""
    distribution, confusion = [], []
    for j, (name, _, low, high) in enumerate(TRAITS):
        teacher = np.asarray(actual[:, j], dtype=int)
        model = category_values(prediction[:, j], low, high)
        for category in range(low, high + 1):
            distribution.append(
                {
                    "Dimensi": name.capitalize(),
                    "Skor": category,
                    "Jumlah guru": int((teacher == category).sum()),
                    "Jumlah prediksi": int((model == category).sum()),
                    "Kategori prediksi unik": len(np.unique(model)),
                }
            )
            for predicted in range(low, high + 1):
                confusion.append(
                    {
                        "Dimensi": name.capitalize(),
                        "Skor guru": category,
                        "Skor prediksi": predicted,
                        "Jumlah": int(
                            ((teacher == category) & (model == predicted)).sum()
                        ),
                    }
                )
    return pd.DataFrame(distribution), pd.DataFrame(confusion)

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

def majority_baseline(bundle, split, result):
    rows = []
    for fold in result["folds"]:
        train = np.asarray(split["folds"][fold["fold"] - 1]["train"], dtype=int)
        actual = raw_joint_targets(bundle, fold["indices"])
        majority = np.zeros_like(actual)
        mean = np.zeros_like(actual)
        for j, (_, _, low, high) in enumerate(TRAITS):
            cats = np.arange(low, high + 1)
            majority[:, j] = cats[
                np.array([(bundle.y[train, j] == c).sum() for c in cats]).argmax()
            ]
            mean[:, j] = bundle.y[train, j].mean()
        for name, pred in [
            ("Selalu skor mayoritas TRAIN", majority),
            ("Selalu rata-rata TRAIN", mean),
        ]:
            table = evaluation_table(actual, pred)
            table.insert(0, "Fold", fold["fold"])
            table.insert(0, "Pembanding", name)
            rows.append(table)
    return pd.concat(rows, ignore_index=True)

def history_report_row(h, stage, fold):
    return {
        "Tahap": stage,
        "Fold": fold,
        "Epoch": h["epoch"],
        "Loss MSE 4 trait": h["loss"],
        "RMSE normalisasi latih online": h["train_RMSE_log"],
        "RMSE normalisasi validasi EMA": h.get("validation_RMSE_log"),
        "Best epoch sejauh ini": h["best_epoch_so_far"],
        "Penghitung early stopping": h["early_stopping_counter"],
        "Durasi kumulatif (menit)": h["elapsed_seconds"] / 60,
        "Alpha LMF online": h.get("lmf_alpha"),
        "LR akhir epoch": h["learning_rates_end"],
        "Update optimizer": h["optimizer_updates"],
        "Langkah AMP dilewati": h["AMP_skips"],
    }

def save_checkpoint_atomic(payload, path):
    """Marker selesai baru ditulis setelah bobot dan prediksi fit tersimpan."""
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(payload, pending)
    pending.replace(path)


def prepare_run_folder(name):
    """Simpan langsung ke Drive pada Colab; nama tetap untuk reconnect notebook yang sama."""
    if "google.colab" in sys.modules:
        from google.colab import drive

        drive.mount("/content/drive", force_remount=False)
        storage = Path("/content/drive/MyDrive/AES_Empat_Trait_Linear")
        print("Checkpoint otomatis tersimpan di Google Drive.")
    else:
        storage = Path.cwd() / "AES_Empat_Trait_Linear"
        print("Di luar Colab: checkpoint disimpan lokal di", storage)
    folder = storage / name
    folder.mkdir(parents=True, exist_ok=True)
    print("Folder run:", folder)
    return folder
