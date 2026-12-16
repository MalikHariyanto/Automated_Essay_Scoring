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
for name, requirement in core.items():
    try:
        current = metadata.version(name)
    except metadata.PackageNotFoundError as e:
        raise RuntimeError(
            "Pustaka dasar " + name + " belum tersedia. Gunakan runtime Colab baru."
        ) from e
    if not Requirement(requirement).specifier.contains(current):
        raise RuntimeError(name + " " + current + " tidak didukung. Gunakan runtime Colab baru.")
requirements = ["transformers==4.48.3", "openpyxl>=3.1,<4", "matplotlib>=3.6,<4"]
needed = []
for requirement in requirements:
    req = Requirement(requirement)
    try:
        current = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        current = None
    if current is None or not req.specifier.contains(current):
        if req.name in sys.modules:
            raise RuntimeError(
                req.name
                + " sudah dimuat dengan versi berbeda; Restart session lalu Run all notebook ini."
            )
        needed.append(requirement)
if needed:
    from pathlib import Path

    constraint = Path("/tmp/skripsi_final_core_constraints.txt")
    constraint.write_text("".join((k + "==" + metadata.version(k) + "\n" for k in core)))
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--constraint",
            str(constraint),
            *needed,
        ]
    )
if "transformers" in sys.modules:
    from transformers.utils import import_utils as old_import_utils

    if getattr(old_import_utils, "_tf_available", False) or getattr(
        old_import_utils, "_flax_available", False
    ):
        raise RuntimeError("Backend lama masih aktif; Restart session lalu Run all notebook ini.")
print(
    "Setup selesai; hanya PyTorch text encoder. Protobuf/SentencePiece tidak dipasang atau dikonversi."
)
import importlib.util
import os, sys, json, math, hashlib, random, warnings, re, itertools, unicodedata, zipfile, subprocess, gc, logging, html
from collections import Counter, defaultdict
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

CODE_SHA256 = "c3d0a96135047445272e428b5f68c5bc44b525ef4211552370aa3dfea92c83a5"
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
 'architecture_variant': 2}
BASELINE_HISTORY = []
BASE_CONFIG.update(input_policy="question_reference_answer_full_windows_v1", input_format="single_sequence")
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

ROOT = prepare_run_folder('AES_Revisi_Baseline256_S3_Residual_LMF')
ROOT.mkdir(parents=True, exist_ok=True)
cfg = {**BASE_CONFIG, "output": str(ROOT / "cache")}
print("S1/S2/S3 — konfigurasi bersama")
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


input_paths = download_inputs(ROOT / "input")
bundle = validate_dataset(input_paths["dataset"])
display(
    pd.DataFrame(
        [
            {
                "Data sumber": bundle.summary["before_cleaning"],
                "Data dianalisis": len(bundle.rows),
                "Jawaban dipisahkan": len(bundle.summary["excluded_records"]),
                "Siswa": bundle.summary["students_retained"],
            }
        ]
    )
)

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

rubric_texts = rubric_excel_descriptors(input_paths["rubric"].read_bytes())
rubric_texts, rubric_hash = read_rubric_descriptors(
    None, "Rubrik guru; SHA256:" + digest(input_paths["rubric"]), rubric_texts
)
cfg.update(rubric_texts=rubric_texts, rubric_descriptors_sha256=rubric_hash,
           input_policy="question_reference_answer_full_windows_v1", input_format="single_sequence",
           rubric_input="reference_only")

def validate_rubric_categories(texts):
    for name, _, low, high in TRAITS:
        categories = {int(v) for v in re.findall(r"Skor\s+(\d+)\s*:", texts[name])}
        if categories != set(range(low, high + 1)):
            raise ValueError("Kategori model tidak sesuai rubrik resmi: " + name)
    print("Kategori rubrik: Isi 0–4; Organisasi, Kebahasaan dan Mekanik 0–2.")
    print("Skor nol diterima seperti kategori lain; tidak dihapus atau diganti.")
validate_rubric_categories(rubric_texts)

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


split = make_joint_split(bundle)
if split["split_sha256"] != "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d":
    raise ValueError("Pembagian data berubah dari acuan 2690 jawaban.")
print(
    "Development:",
    len(split["development"]),
    "| TEST:",
    len(split["test"]),
    "| CV:",
    len(split["folds"]),
    "fold",
)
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
    print("Tokenizer tiap encoder tetap terpisah; baseline memakai CLS layer terakhir.")
    print("Contoh:", len(mapping), "window; token:", tuple(windows["input_ids"].shape))
    print("Token tidak tercakup:", details[0]["all_tokens_uncovered"])


roberta_tokenizer = tokenizer(cfg, "roberta")
show_input_example(bundle, cfg, roberta_tokenizer)

def bge_features(bundle, cfg, output):
    print("BGE frozen: hidden layer terakhir untuk baseline S2; ScalarMix/attention hanya S3.")
    return None





bge = None
rubric_vectors = None
print("Fitur BGE disiapkan saat skenario S2/S3 dijalankan.")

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
        if self.cfg["scenario"] in ("S1", "S2"):
            return baseline_pooled_role(self, indices, role)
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
    if cfg["scenario"] in ("S1", "S2"):
        return Baseline256Model(backbone, cfg)
    return CommonAttentionModel(backbone, cfg)


display(
    pd.DataFrame(
        [
            {
                "Skenario": "S1",
                "Esai": "RoBERTa768",
                "Rubrik": "RoBERTa768 trainable",
                "Modul": "attention per trait",
            },
            {
                "Skenario": "S2",
                "Esai": "BGE1024 frozen",
                "Rubrik": "BGE1024 frozen",
                "Modul": "interaksi fitur64 per trait",
            },
            {
                "Skenario": "S3",
                "Esai": "concat768+256",
                "Rubrik": "concat1024+768",
                "Modul": "query64 per trait",
            },
        ]
    )
)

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
        "Tahap": stage, "Fold": fold, "Epoch": h["epoch"],
        "Loss MSE 4 trait": h["loss"], "RMSE normalisasi latih online": h["train_RMSE_log"],
        "RMSE normalisasi validasi": h.get("validation_RMSE_log"),
        "Bobot validasi": h["inference_weights"], "Update EMA kumulatif": h["ema_updates"],
        "Best epoch sejauh ini": h["best_epoch_so_far"],
        "Penghitung early stopping": h["early_stopping_counter"],
        "Durasi kumulatif (menit)": h["elapsed_seconds"]/60,
        "Alpha LMF online": h.get("lmf_alpha"), "LR akhir epoch": h["learning_rates_end"],
        "Update optimizer": h["optimizer_updates"], "Langkah AMP dilewati": h["AMP_skips"],
    }

def save_checkpoint_atomic(payload, path):
    """Marker selesai baru ditulis setelah bobot dan prediksi fit tersimpan."""
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(payload, pending)
    pending.replace(path)



class Baseline256Model(nn.Module):
    """Shared CLS feature -> learnable projection256 -> four independent MLPs."""
    def __init__(self, roberta, cfg):
        super().__init__()
        self.scenario = cfg["scenario"]
        if self.scenario not in ("S1", "S2"):
            raise ValueError("Baseline256Model hanya untuk S1/S2.")
        self.roberta = roberta
        width = 768 if self.scenario == "S1" else 1024
        self.projection = nn.Linear(width, 256)
        self.trait_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(256, 256), nn.GELU(),
                                nn.Dropout(cfg["simple_dropout"]), nn.Linear(256, 1))
            for name, *_ in TRAITS
        })

    def forward(self, roberta_parts=None, bge_parts=None):
        cls = (roberta_parts if self.scenario == "S1" else bge_parts)[0]
        if self.scenario == "S2":
            cls = normalize(cls, dim=-1)
        features = self.projection(cls)
        return torch.cat([self.trait_heads[name](features) for name, *_ in TRAITS], dim=1)

def baseline_pooled_role(engine, indices, role):
    """Last-layer CLS per window, averaged per answer. No learned pooling/attention."""
    rows = [engine.bundle.rows[int(i)] for i in indices]
    tok = engine.tok if role == "roberta" else engine.bge_tok
    windows, mapping, _ = pair_batch_windows(
        [r["text"] for r in rows], [(r["question"], r["reference"]) for r in rows],
        tok, str(engine.device), engine.cfg[role+"_max_length"],
        engine.cfg[role+"_overlap"], engine.cfg,
    )
    parts = []
    size = engine.cfg["bge_batch"] if role == "bge" else len(mapping)
    for start in range(0, len(mapping), size):
        chunk = {k: v[start:start+size] for k, v in windows.items()}
        if role == "bge":
            engine.frozen_bge.eval()
            with torch.no_grad():
                encoded = engine.frozen_bge(**chunk, output_hidden_states=False, return_dict=True)
        else:
            encoded = engine.model.roberta(**chunk, output_hidden_states=False, return_dict=True)
        first = chunk["attention_mask"].long().argmax(dim=1)
        parts.append(encoded.last_hidden_state[
            torch.arange(len(first), device=first.device), first
        ])
    pooled = mean_by_essay(torch.cat(parts), mapping, len(indices))
    return pooled, None

def architecture_audit(model, cfg):
    basic = cfg["scenario"] in ("S1", "S2")
    forbidden = ["roberta_pooling", "bge_pooling", "prompt_residual", "trait_residual", "fusion"]
    if basic and any(hasattr(model, name) for name in forbidden):
        raise ValueError("Baseline masih mempunyai modul khusus S3.")
    if len(model.trait_heads) != 4:
        raise ValueError("Wajib empat head.")
    if cfg["use_ema"] != (cfg["scenario"] == "S3"):
        raise ValueError("EMA hanya digunakan S3.")
    if basic and any(not p.requires_grad for p in model.projection.parameters()):
        raise ValueError("Proyeksi baseline harus learnable.")
    return {
        "scenario": cfg["scenario"], "model_class": type(model).__name__,
        "head_count": len(model.trait_heads), "head_input_dim": 256 if basic else 1024,
        "hidden_dim": 256, "inference_weights": cfg["inference_weights"],
        "projection_trainable": all(p.requires_grad for p in model.projection.parameters()),
        "scalar_mix": not basic, "prompt_attention": not basic, "intertrait_attention": not basic,
        "residual_lmf": hasattr(model, "fusion"),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters_in_model": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "bge_backbone_trainable": False,
    }

def parameter_report(model, cfg):
    return pd.DataFrame([
        {"Parameter": name, "Shape": str(list(p.shape)), "Jumlah": p.numel(), "Dilatih": p.requires_grad}
        for name, p in model.named_parameters()
    ])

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
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": cfg["inference_weights"]},
            folder / "model_final_refit.pt",
        )
        names.append("model_final_refit.pt")
    else:
        save_checkpoint_atomic(
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": cfg["inference_weights"], "best_epoch": info["best_epoch"]},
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
    audit = architecture_audit(model, cfg)
    parameters = parameter_report(model, cfg).to_dict("records")
    ema = WeightEMA(model, cfg["ema_maximum_decay"], cfg["ema_offset"]) if cfg["use_ema"] else None
    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok) if ema is not None else engine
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
                    if ema is not None:
                        ema.update(model)
                    active_updates += 1
                scheduler.step()
        row = {
            "epoch": epoch,
            "loss": sums[0] / len(training),
            "trait_loss": sums[1] / len(training),
            "inference_weights": cfg["inference_weights"],
            "ema_updates": ema.updates if ema is not None else 0,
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
                    k: v.detach().cpu().clone() for k, v in evaluation.model.state_dict().items()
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
        evaluation.model.load_state_dict(best_state)
    final = {k: v.detach().cpu().clone() for k, v in evaluation.model.state_dict().items()}
    info = {
        "online_last": {"indices": online_indices, "prediction": online_prediction},
        "organization_weights": organization,
        "scheduler_horizon_epochs": epochs,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "history": history,
        "seconds": time.monotonic() - started,
        "optimizer_counts": counts,
        "architecture_audit": audit,
        "parameter_report": parameters,
        "optimizer_rates_initial": {g["name"]: g["initial_lr"] for g in groups},
        "ema_updates": ema.updates if ema is not None else 0,
        "inference_weights": cfg["inference_weights"],
        "training_indices": list(map(int, training)),
        "BGE_encoder_trained": False,
        "lmf_alpha_inference": float(evaluation.model.fusion.alpha.detach().cpu()) if hasattr(evaluation.model, "fusion") else None,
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
    if payload["code"] != CODE_SHA256 or payload["inference_weights"] != cfg["inference_weights"]:
        raise ValueError("Checkpoint bukan model final revisi ini atau jenis bobot berbeda.")
    requested = {k: v for k, v in cfg.items() if k != "stage"}
    recorded = {k: v for k, v in payload["cfg"].items() if k != "stage"}
    if identity(requested) != identity(recorded):
        raise ValueError("Konfigurasi loader berbeda dari checkpoint.")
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
    tables05["Arsitektur Aktual"] = pd.DataFrame([refit["architecture_audit"]])
    tables05["Parameter Dilatih"] = pd.DataFrame(refit["parameter_report"])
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
                "Minimum pooled RMSE normalisasi empat trait; bobot validasi online S1/S2 dan EMA S3. Refit ceil median best epoch CV.",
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
    """Exactly one result ZIP. No per-scenario ZIP and no nested archives."""
    root=Path(root)
    if set(results)!=set(SCENARIOS):raise ValueError("Ketiga skenario belum selesai.")
    members=[]
    for scenario in SCENARIOS:
        folder=Path(results[scenario]["folder"])
        for file in sorted(folder.rglob("*")):
            if file.is_file() and file.suffix not in (".zip",".pending"):
                members.append((file,scenario+"/"+file.relative_to(folder).as_posix()))
    members.append((Path(comparison),"Ringkasan_Penelitian.xlsx"))
    for name in ("Grafik","Encoding","input"):
        folder=root/name
        if folder.is_dir():
            members.extend((file,name+"/"+file.relative_to(folder).as_posix())
                           for file in sorted(folder.rglob("*")) if file.is_file() and file.suffix not in (".zip",".pending"))
    if len(set(name for _,name in members))!=len(members):raise ValueError("Nama file paket bertabrakan.")
    manifest={"code":CODE_SHA256,"files":[{"file":name,"bytes":file.stat().st_size,"sha256":digest(file)} for file,name in members]}
    path=root/"Hasil_AES_Revisi.zip";pending=path.with_suffix(".zip.pending")
    with zipfile.ZipFile(pending,"w",allowZip64=True) as z:
        for file,name in members:
            z.write(file,name,compress_type=zipfile.ZIP_STORED if file.suffix in (".pt",".npz",".xlsx") else zipfile.ZIP_DEFLATED)
        z.writestr("Daftar_File.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(pending) as z:
        if z.testzip() is not None:raise ValueError("ZIP hasil rusak.")
        for record in manifest["files"]:
            checksum=hashlib.sha256()
            with z.open(record["file"]) as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b""):checksum.update(chunk)
            if checksum.hexdigest()!=record["sha256"]:raise ValueError("Isi ZIP berbeda dari file asli.")
    pending.replace(path)
    print("Satu ZIP hasil siap:",path,flush=True)
    print("Ukuran:",round(path.stat().st_size/1024**2,1),"MB. Salinan tetap di Drive.",flush=True)
    return path

def configure_scenario(shared, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Skenario harus S1/S2/S3.")
    cfg = {**shared, "scenario": scenario}
    cfg.update(
        candidate=f"revisi_{scenario}_baseline256" if scenario != "S3" else "revisi_S3_residual_lmf", architecture_variant=2,
        encoder_lr=5e-6, s3_encoder_lr=5e-6, head_lr=1e-4, projection_lr=1e-4,
        s3_mlp_lr=1e-4, s3_layers_lr=1e-4, weight_decay=0.03, warmup_ratio=0.10,
        organization_loss_ratio=1.0, simple_hidden=256, simple_dropout=0.30,
        s3_mlp_dropout=0.30, scalar_mix_layers=4, scalar_mix_gamma_initial=1.0,
        input_policy="question_reference_answer_full_windows_v1", input_format="single_sequence",
        rubric_in_encoder=False, rubric_encoder="Tidak ada; rubrik hanya acuan kategori dan laporan",
        parent_recipe="revisi_baseline256_s3_lmf_v1", training_parameter_source="fixed_encoder_5e-6_head_1e-4",
        output_parameterization="four_independent_linear_scores",
        attention_policy="prompt_all_traits_both_paths_then_intertrait_256",
        BGE_encoding_mode="frozen_online_hidden_states", s3_fusion="concat_plus_residual_lmf",
        lmf_rank=4, lmf_alpha_initial=0.0, lmf_dropout=0.30,
        loss_policy="uniform_MSE_four_traits_only", metric_policy="raw_per_trait_then_macro_four",
        seed=42, use_ema=scenario == "S3", inference_weights="ema" if scenario == "S3" else "online",
        head_input_dim=1024 if scenario == "S3" else 256,
    )
    if scenario != "S3":
        for key in ["scalar_mix_layers", "scalar_mix_gamma_initial", "lmf_rank", "lmf_alpha_initial", "lmf_dropout",
                    "ema_maximum_decay", "ema_offset", "s3_encoder_lr", "s3_mlp_lr", "s3_layers_lr", "s3_mlp_dropout", "fusion_layer_norm"]:
            cfg.pop(key, None)
        cfg.update(attention_policy="none", s3_fusion="none", baseline_pooling="last_layer_cls_mean_windows",
                   BGE_encoding_mode="not_used" if scenario=="S1" else "frozen_last_layer_cls")
    return cfg


def scenario_settings_table(shared):
    rows = []
    for scenario in SCENARIOS:
        rows.append({
            "Skenario": scenario,
            "Arsitektur": {
                "S1": "RoBERTa768 fine-tuning; last-layer CLS; mean window; Linear768→256; empat MLP256→256→1",
                "S2": "BGE1024 frozen; last-layer CLS; mean window; L2; Linear1024→256; empat MLP256→256→1",
                "S3": "RoBERTa768 + BGE1024→256; ScalarMix/prompt attention per trait; mean window; Residual LMF1024; empat MLP1024→256→1 + intertrait",
            }[scenario],
            "Bobot inferensi": "EMA" if scenario == "S3" else "Online",
            "Input": "Soal, kunci jawaban, jawaban siswa",
            "Encoder dilatih": "Tidak ada; proyeksi dan head dilatih" if scenario == "S2" else "RoBERTa",
        })
    return pd.DataFrame(rows)


cfg.update(
    runtime_versions={k: version(k) for k in ["torch", "transformers", "numpy", "pandas"]},
    dataset_sha256=bundle.source_sha256,
)
SHARED_CONFIG = dict(cfg)
RESULTS = {}
ARCHIVES = {}

display(scenario_settings_table(SHARED_CONFIG))
RUNS = {}  # Simpan metadata CV/refit dan prediksi akhir untuk grafik.

cfg_S1 = configure_scenario(SHARED_CONFIG, "S1")
print("Encoder input gabungan:", cfg_S1["rubric_encoder"])
DIR_S1 = ROOT / (
    "S1_" + identity({"code": CODE_SHA256, "cfg": cfg_S1, "split": split["split_sha256"]})[:16]
)
DIR_S1.mkdir(parents=True, exist_ok=True)
print("S1 — RoBERTa")
result_S1 = run_cross_validation(bundle, split, bge, cfg_S1, rubric_vectors, DIR_S1)
show_result(
    raw_joint_targets(bundle, result_S1["indices"]), result_S1["prediction"], "S1 — Hasil OOF"
)
print("S1 — REFIT | epoch:", result_S1["refit_epochs"])
_, refit_S1 = cached_training(
    DIR_S1 / "refit",
    bundle,
    split["development"],
    None,
    bge,
    {**cfg_S1, "stage": "REFIT"},
    rubric_vectors,
    result_S1["refit_epochs"],
    cfg_S1["seed"],
)
train_S1 = evaluate_saved_model(
    "TRAIN_MODEL_FINAL", split["development"], bundle, bge, cfg_S1, rubric_vectors, DIR_S1
)
show_result(
    raw_joint_targets(bundle, split["development"]), train_S1, "S1 — TRAIN model final (in-sample)"
)
test_S1 = evaluate_saved_model("TEST", split["test"], bundle, bge, cfg_S1, rubric_vectors, DIR_S1)
show_result(raw_joint_targets(bundle, split["test"]), test_S1, "S1 — TEST final")
ARCHIVES["S1"] = export_report(
    bundle, split, bge, rubric_vectors, cfg_S1, result_S1, refit_S1, train_S1, test_S1, DIR_S1
)
RESULTS["S1"] = {"cfg": cfg_S1, "folder": DIR_S1}
RUNS["S1"] = {"cfg": cfg_S1, "folder": DIR_S1, "cv": result_S1, "refit": refit_S1, "test": test_S1}

cfg_S2 = configure_scenario(SHARED_CONFIG, "S2")
print("Encoder input gabungan:", cfg_S2["rubric_encoder"])
bge = bge_features(bundle, cfg_S2, ROOT)
DIR_S2 = ROOT / (
    "S2_" + identity({"code": CODE_SHA256, "cfg": cfg_S2, "split": split["split_sha256"]})[:16]
)
DIR_S2.mkdir(parents=True, exist_ok=True)
print("S2 — BGE-M3 frozen")
result_S2 = run_cross_validation(bundle, split, bge, cfg_S2, rubric_vectors, DIR_S2)
show_result(
    raw_joint_targets(bundle, result_S2["indices"]), result_S2["prediction"], "S2 — Hasil OOF"
)
print("S2 — REFIT | epoch:", result_S2["refit_epochs"])
_, refit_S2 = cached_training(
    DIR_S2 / "refit",
    bundle,
    split["development"],
    None,
    bge,
    {**cfg_S2, "stage": "REFIT"},
    rubric_vectors,
    result_S2["refit_epochs"],
    cfg_S2["seed"],
)
train_S2 = evaluate_saved_model(
    "TRAIN_MODEL_FINAL", split["development"], bundle, bge, cfg_S2, rubric_vectors, DIR_S2
)
show_result(
    raw_joint_targets(bundle, split["development"]), train_S2, "S2 — TRAIN model final (in-sample)"
)
test_S2 = evaluate_saved_model("TEST", split["test"], bundle, bge, cfg_S2, rubric_vectors, DIR_S2)
show_result(raw_joint_targets(bundle, split["test"]), test_S2, "S2 — TEST final")
ARCHIVES["S2"] = export_report(
    bundle, split, bge, rubric_vectors, cfg_S2, result_S2, refit_S2, train_S2, test_S2, DIR_S2
)
RESULTS["S2"] = {"cfg": cfg_S2, "folder": DIR_S2}
RUNS["S2"] = {"cfg": cfg_S2, "folder": DIR_S2, "cv": result_S2, "refit": refit_S2, "test": test_S2}

cfg_S3 = configure_scenario(SHARED_CONFIG, "S3")
print("Encoder input gabungan:", cfg_S3["rubric_encoder"])
bge = bge_features(bundle, cfg_S3, ROOT)
DIR_S3 = ROOT / (
    "S3_" + identity({"code": CODE_SHA256, "cfg": cfg_S3, "split": split["split_sha256"]})[:16]
)
DIR_S3.mkdir(parents=True, exist_ok=True)
print("S3 — Fusion residual LMF")
result_S3 = run_cross_validation(bundle, split, bge, cfg_S3, rubric_vectors, DIR_S3)
show_result(
    raw_joint_targets(bundle, result_S3["indices"]), result_S3["prediction"], "S3 — Hasil OOF"
)
print("S3 — REFIT | epoch:", result_S3["refit_epochs"])
_, refit_S3 = cached_training(
    DIR_S3 / "refit",
    bundle,
    split["development"],
    None,
    bge,
    {**cfg_S3, "stage": "REFIT"},
    rubric_vectors,
    result_S3["refit_epochs"],
    cfg_S3["seed"],
)
train_S3 = evaluate_saved_model(
    "TRAIN_MODEL_FINAL", split["development"], bundle, bge, cfg_S3, rubric_vectors, DIR_S3
)
show_result(
    raw_joint_targets(bundle, split["development"]), train_S3, "S3 — TRAIN model final (in-sample)"
)
test_S3 = evaluate_saved_model("TEST", split["test"], bundle, bge, cfg_S3, rubric_vectors, DIR_S3)
show_result(raw_joint_targets(bundle, split["test"]), test_S3, "S3 — TEST final")
ARCHIVES["S3"] = export_report(
    bundle, split, bge, rubric_vectors, cfg_S3, result_S3, refit_S3, train_S3, test_S3, DIR_S3
)
RESULTS["S3"] = {"cfg": cfg_S3, "folder": DIR_S3}
RUNS["S3"] = {"cfg": cfg_S3, "folder": DIR_S3, "cv": result_S3, "refit": refit_S3, "test": test_S3}

def download_final_result(path):
    from google.colab import files

    path = Path(path)
    if not path.is_file() or path.suffix != ".zip":
        raise ValueError("Paket ZIP belum tersedia.")
    print("Mengunduh satu paket lengkap:", path.name)
    files.download(str(path))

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

comparison = comparison_reports(ARCHIVES, ROOT / "perbandingan")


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


SOAL = ""
KUNCI_JAWABAN = ""
JAWABAN_SISWA = ""
if all((t.strip() for t in [SOAL, KUNCI_JAWABAN, JAWABAN_SISWA])):
    for scenario, record in RESULTS.items():
        print(scenario)
        display(
            predict_answer(
                SOAL, KUNCI_JAWABAN, JAWABAN_SISWA, record["cfg"], rubric_vectors, record["folder"]
            )
        )
else:
    print("Opsional: isi tiga teks dan ulang section ini untuk prediksi baru.")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_plot(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

def draw_training_graphs(root, runs):
    for scenario in SCENARIOS:
        result, refit = runs[scenario]["cv"], runs[scenario]["refit"]
        for fold in result["folds"]:
            h = fold["info"]["history"]
            x = [r["epoch"] for r in h]
            fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
            ax[0].plot(x, [r["loss"] for r in h], label="Loss latih online", color="#16776b")
            ax[0].plot(x, [r["validation_RMSE_log"]**2 for r in h],
                       label="MSE validasi "+runs[scenario]["cfg"]["inference_weights"], color="#c47838")
            ax[0].set_ylabel("MSE target normalisasi")
            ax[1].plot(x, [r["train_RMSE_log"] for r in h], label="Latih online, selama update", color="#16776b")
            ax[1].plot(x, [r["validation_RMSE_log"] for r in h],
                       label="Validasi "+runs[scenario]["cfg"]["inference_weights"], color="#c47838")
            ax[1].axvline(fold["info"]["best_epoch"], linestyle="--", color="#7e668f", label="Best epoch")
            ax[1].set_ylabel("RMSE normalisasi empat trait")
            for a in ax: a.set_xlabel("Epoch"); a.legend(fontsize=8); a.grid(alpha=.2)
            fig.suptitle(f"{scenario} | CV fold {fold['fold']} | tanpa TEST per epoch")
            save_plot(fig, Path(root)/"Grafik/Training_dan_Validasi"/f"{scenario}_Fold_{fold['fold']}")
        h = refit["history"]; x = [r["epoch"] for r in h]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        ax[0].plot(x, [r["loss"] for r in h], color="#16776b"); ax[0].set_ylabel("Loss MSE latih")
        ax[1].plot(x, [r["train_RMSE_log"] for r in h], color="#16776b"); ax[1].set_ylabel("RMSE normalisasi latih online")
        for a in ax: a.set_xlabel("Epoch refit"); a.grid(alpha=.2)
        fig.suptitle(f"{scenario} | Refit seluruh development | tanpa validasi refit")
        save_plot(fig, Path(root)/"Grafik/Refit"/f"{scenario}_Refit")

def draw_test_graphs(root, bundle, split, runs):
    actual = raw_joint_targets(bundle, split["test"])
    matrices = []
    fig, axes = plt.subplots(3, 4, figsize=(20, 13), layout="constrained")
    for row, scenario in enumerate(SCENARIOS):
        pred = runs[scenario]["test"]
        for j, (name, _, low, high) in enumerate(TRAITS):
            ax = axes[row, j]; cats = np.arange(low, high+1)
            teacher = actual[:, j].astype(int); model = category_values(pred[:, j], low, high)
            cm = np.zeros((len(cats), len(cats)), dtype=int)
            np.add.at(cm, (teacher-low, model-low), 1)
            support = cm.sum(1)
            pct = np.divide(cm*100., support[:, None], out=np.zeros_like(cm, dtype=float), where=support[:, None]>0)
            shown = np.ma.masked_where(np.broadcast_to((support==0)[:, None], cm.shape), pct)
            image = ax.imshow(shown, vmin=0, vmax=100, cmap="Blues")
            for y in range(len(cats)):
                for x in range(len(cats)):
                    label = f"{cm[y,x]}\n({pct[y,x]:.1f}%)" if support[y] else "0\n(tanpa contoh)"
                    ax.text(x, y, label, ha="center", va="center", fontsize=9,
                            color="white" if pct[y,x]>55 and support[y] else "#243f3c")
                    matrices.append([scenario, name, int(cats[y]), int(cats[x]), int(cm[y,x]),
                                     int(support[y]), float(pct[y,x]) if support[y] else None])
            ax.set_xticks(range(len(cats)), cats); ax.set_yticks(range(len(cats)), cats)
            ax.set_xlabel("Skor model"); ax.set_ylabel("Skor guru")
            ax.set_title(f"{scenario} — {name.capitalize()} | N={len(actual)}")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Persentase per skor guru (%)", shrink=.6)
    fig.suptitle("Confusion matrix TEST | jumlah jawaban dan persentase baris | kategori legal", fontsize=16)
    save_plot(fig, Path(root)/"Grafik/Confusion_Matrix_Gabungan")
    write_workbook(Path(root)/"Grafik/Data_Grafik.xlsx", {
        "Confusion Matrix": pd.DataFrame(matrices, columns=["Skenario","Trait","Guru","Model","Jumlah","Jumlah skor guru","Persentase baris"])
    })
    metrics = {s: evaluation_table(actual, runs[s]["test"]) for s in SCENARIOS}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, metric in zip(axes.flat, METRICS):
        x = np.arange(4)
        for k, scenario in enumerate(SCENARIOS):
            ax.bar(x+(k-1)*.24, metrics[scenario][metric].to_numpy(), width=.24, label=scenario)
        ax.set_xticks(x, [n.capitalize() for n,*_ in TRAITS]); ax.set_ylabel(metric)
        ax.set_title(metric+" per trait — TEST"); ax.legend(); ax.grid(axis="y", alpha=.2)
    save_plot(fig, Path(root)/"Grafik/Hasil_Test/Metrik_Per_Trait")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, metric in zip(axes.flat, METRICS):
        values = [float(metrics[s][metric].mean()) if metrics[s][metric].notna().all() else np.nan for s in SCENARIOS]
        ax.bar(SCENARIOS, values, color=["#387f77","#c49b5b","#8873a3"])
        for i,v in enumerate(values):
            if np.isfinite(v): ax.annotate(f"{v:.6f}", (i,v), xytext=(0,4), textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(metric+" — rata-rata empat trait"); ax.grid(axis="y", alpha=.2)
    save_plot(fig, Path(root)/"Grafik/Hasil_Test/Metrik_Rata_Rata")
    fig_scatter, sc = plt.subplots(3, 4, figsize=(18, 12), layout="constrained")
    fig_error, er = plt.subplots(3, 4, figsize=(18, 12), layout="constrained")
    fig_dist, ds = plt.subplots(3, 4, figsize=(18, 12), layout="constrained")
    for j,(name,_,low,high) in enumerate(TRAITS):
        all_pred=np.concatenate([runs[s]["test"][:,j] for s in SCENARIOS])
        bottom=min(low,float(all_pred.min()));top=max(high,float(all_pred.max()));pad=max(.1,(top-bottom)*.05)
        errors=np.concatenate([runs[s]["test"][:,j]-actual[:,j] for s in SCENARIOS])
        bins=np.linspace(float(errors.min())-.01,float(errors.max())+.01,21)
        cats=np.arange(low,high+1)
        for row,scenario in enumerate(SCENARIOS):
            pred=runs[scenario]["test"][:,j]
            ax=sc[row,j];ax.scatter(actual[:,j],pred,s=12,alpha=.2,color="#16776b")
            ax.plot([low,high],[low,high],"--",color="#c47838")
            ax.set_xlim(bottom-pad,top+pad);ax.set_ylim(bottom-pad,top+pad)
            ax.set_xlabel("Skor guru");ax.set_ylabel("Prediksi kontinu");ax.set_title(scenario+" — "+name)
            ax=er[row,j];ax.hist(pred-actual[:,j],bins=bins,color="#16776b");ax.axvline(0,color="#c47838",linestyle="--")
            ax.set_xlabel("Prediksi − guru (poin)");ax.set_ylabel("Jumlah");ax.set_title(scenario+" — "+name)
            teacher=np.array([(actual[:,j]==c).sum() for c in cats]);model=category_values(pred,low,high)
            counts=np.array([(model==c).sum() for c in cats]);ax=ds[row,j]
            ax.bar(cats-.18,teacher,width=.36,label="Guru",color="#16776b");ax.bar(cats+.18,counts,width=.36,label="Model",color="#c47838")
            ax.set_xticks(cats);ax.set_title(scenario+" — "+name);ax.legend(fontsize=8);ax.set_ylabel("Jumlah jawaban")
    fig_scatter.suptitle("Skor guru dan prediksi kontinu — TEST");fig_error.suptitle("Distribusi selisih skor — TEST")
    fig_dist.suptitle("Distribusi kategori skor guru dan model — TEST")
    save_plot(fig_scatter,Path(root)/"Grafik/Hasil_Test/Guru_dan_Prediksi")
    save_plot(fig_error,Path(root)/"Grafik/Hasil_Test/Selisih_Skor")
    save_plot(fig_dist,Path(root)/"Grafik/Hasil_Test/Distribusi_Skor")
    return metrics

draw_training_graphs(ROOT, RUNS)
TEST_TABLES = draw_test_graphs(ROOT, bundle, split, RUNS)
print("Grafik selesai:", ROOT / "Grafik")
def encoding_vector_text(vector, trait, stage):
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Vektor ekspor tidak valid.")
    numbers = [format(float(v), ".9g") for v in vector]
    if not np.array_equal(np.asarray([float(x) for x in numbers], np.float32), vector):
        raise ValueError("Nilai vektor berubah saat ditulis sebagai teks.")
    value = f"{trait} | {len(vector)} komponen | {stage}\n["+", ".join(numbers)+"]"
    if len(value) > 32767:
        raise ValueError("Vektor melampaui kapasitas satu sel Excel.")
    return value

def encoding_student_indices(bundle, split):
    # Aturan sama dengan demo aplikasi: siswa TEST lengkap pertama menurut urutan ID.
    students = defaultdict(list)
    for index in split["test"]:
        students[bundle.rows[index]["student"]].append(int(index))
    for student in sorted(students):
        indices = sorted(students[student], key=lambda i: int(bundle.rows[i]["response_number"]))
        if len(indices) == 10 and [int(bundle.rows[i]["response_number"]) for i in indices] == list(range(1, 11)):
            return indices
    raise ValueError("Tidak ditemukan siswa TEST dengan 10 soal lengkap untuk contoh encoding.")

def encoding_capture(model, engine, cfg, index, check_plain=False):
    """Observe original forward with hooks. Never replace module outputs."""
    records, handles, tokens = {}, [], {}
    def collect(key, value):
        a = value.detach().float().cpu().numpy().copy()
        if not np.isfinite(a).all(): raise ValueError("Tensor encoding tidak finite: "+key)
        records.setdefault(key, []).append(a)
    def hook(module, key, choose=lambda x: x):
        handles.append(module.register_forward_hook(lambda _m, _i, out: collect(key, choose(out))))
    def parts(_module, _args, kwargs):
        for role in ("roberta", "bge"):
            if role+"_parts" in kwargs:
                cls, context = kwargs[role+"_parts"]
                collect(role+"_CLS_pool", cls)
                if context is not None: collect(role+"_context_pool", context)
    handles.append(model.register_forward_pre_hook(parts, with_kwargs=True))
    roles = ("roberta",) if cfg["scenario"] == "S1" else ("bge",) if cfg["scenario"] == "S2" else ("roberta", "bge")
    versions = [(p, p._version) for p in [*model.parameters(), *model.buffers()]]
    if engine.frozen_bge is not None:
        versions += [(p, p._version) for p in [*engine.frozen_bge.parameters(), *engine.frozen_bge.buffers()]]
    try:
        row = engine.bundle.rows[index]
        for role in roles:
            tok = engine.tok if role == "roberta" else engine.bge_tok
            backbone = model.roberta if role == "roberta" else engine.frozen_bge
            backbone.eval()
            hook(backbone.get_input_embeddings(), role+"_token_embedding")
            hook(backbone, role+"_token_last_hidden", lambda out: out.last_hidden_state)
            windows, mapping, details = pair_batch_windows(
                [row["text"]], [(row["question"], row["reference"])], tok,
                str(engine.device), cfg[role+"_max_length"], cfg[role+"_overlap"], cfg,
            )
            tokens[role] = {"input_ids": windows["input_ids"].cpu().numpy(),
                            "attention_mask": windows["attention_mask"].cpu().numpy(),
                            "mapping": mapping.cpu().numpy(), "details": details,
                            "tokens": [tok.convert_ids_to_tokens(x.tolist()) for x in windows["input_ids"].cpu()]}
        if cfg["scenario"] != "S3":
            hook(model.projection, "head_input_shared")
        else:
            hook(model.roberta_norm, "roberta_norm")
            hook(model.projection, "bge_projection")
            hook(model.fusion, "fusion")
        for name, *_ in TRAITS:
            hook(model.trait_heads[name][2], "hidden_"+name)
            handles.append(model.trait_heads[name][3].register_forward_pre_hook(
                lambda _m, args, key="updated_"+name: collect(key, args[0])))
        with torch.no_grad():
            prediction = engine.forward([index]).float().cpu().numpy()[0]
        for h in handles: h.remove()
        handles.clear()
        delta = None
        if check_plain:
            with torch.no_grad(): plain = engine.forward([index]).float().cpu().numpy()[0]
            delta = float(np.max(np.abs(plain-prediction)))
            if not np.allclose(prediction, plain, atol=1e-5, rtol=1e-5):
                raise ValueError("Prediksi berubah saat hook encoding digunakan.")
        if any(p._version != version for p,version in versions):
            raise ValueError("Parameter model berubah saat encoding.")
        arrays = {}
        for key, values in records.items():
            if key in ("bge_projection", "fusion"):
                if len(values)!=2: raise ValueError("Jumlah panggilan fusion/proyeksi tidak sesuai.")
                arrays[key+"_features"], arrays[key+"_context"] = values
            else: arrays[key] = np.concatenate(values, axis=0)
        if cfg["scenario"] == "S3":
            features = arrays["fusion_features"][0]
            arrays["S3_concat_base"] = np.concatenate([arrays["roberta_norm"], arrays["bge_projection_features"]], axis=-1)
            arrays["S3_residual_added"] = arrays["fusion_features"]-arrays["S3_concat_base"]
            arrays["lmf_alpha"] = np.asarray(float(model.fusion.alpha.detach().cpu()), dtype=np.float32)
        else:
            # The same256-vector is supplied to all four independent baseline heads.
            features = np.repeat(arrays["head_input_shared"], 4, axis=0)
        arrays["head_input_four_traits"] = features
        arrays["prediction_normalized"] = prediction
        for role,data in tokens.items():
            for key in ["input_ids", "attention_mask", "mapping"]: arrays[role+"_"+key] = data[key]
            for key in ["token_embedding", "token_last_hidden"]:
                if arrays[role+"_"+key].shape[:2] != data["input_ids"].shape:
                    raise ValueError("Token dan vektor encoding tidak cocok.")
        return arrays, tokens, delta
    finally:
        for h in handles: h.remove()

def figure_encoding_example(folder, scenario, arrays, tokens):
    for role,data in tokens.items():
        positions=np.flatnonzero(data["attention_mask"][0])[:20]
        values=arrays[role+"_token_last_hidden"][0,positions,:32]
        fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
        limit=float(np.abs(values).max()) or 1.
        image=ax.imshow(values,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
        ax.set_yticks(range(len(positions)),[data["tokens"][0][i] for i in positions],fontsize=8)
        ax.set_xlabel("Komponen d0–d31, preview dari vektor lengkap")
        ax.set_title(f"{scenario} | {role} | token kontekstual | soal1 window pertama")
        fig.colorbar(image,ax=ax,label="Nilai aktual")
        save_plot(fig,Path(folder)/"Gambar"/f"{scenario}_{role}_Token")
    values=arrays["head_input_four_traits"][:,:32]
    fig,ax=plt.subplots(figsize=(12,3.8),layout="constrained")
    limit=float(np.abs(values).max()) or 1.
    image=ax.imshow(values,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
    ax.set_yticks(range(4),[name.capitalize() for name,*_ in TRAITS]);ax.set_xlabel("Komponen d0–d31")
    ax.set_title(f"{scenario} | Fitur sebelum head | {arrays['head_input_four_traits'].shape[1]} komponen lengkap")
    fig.colorbar(image,ax=ax,label="Nilai aktual")
    save_plot(fig,Path(folder)/"Gambar"/f"{scenario}_Fitur_Head")
    if scenario == "S3":
        positions=np.r_[np.arange(16),np.arange(768,784)]
        stages=[arrays['S3_concat_base'][0],arrays['S3_residual_added'][0],arrays['fusion_features'][0]]
        values=np.concatenate([stage[:,positions] for stage in stages])
        fig,ax=plt.subplots(figsize=(13,7),layout="constrained")
        limit=float(np.abs(values).max()) or 1.
        image=ax.imshow(values,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
        ax.set_yticks(range(12),[step+" / "+trait for step in ['Concat dasar','Residual ditambahkan','Fitur akhir'] for trait,*_ in TRAITS])
        ticks=list(range(0,32,4));ax.set_xticks(ticks,[f'd{positions[i]}' for i in ticks])
        ax.set_title('S3 | Tahap fusion | 16 komponen RoBERTa dan 16 proyeksi BGE')
        fig.colorbar(image,ax=ax,label='Nilai aktual pada skala warna bersama')
        save_plot(fig,Path(folder)/'Gambar/S3_Tahap_Fusion')
        fig,ax=plt.subplots(figsize=(13,4));ax.axis('off')
        boxes=[(.14,.7,'RoBERTa\n768 komponen'),(.14,.2,'BGE-M3\n1024 → 256'),
               (.46,.7,'Concat\n1024 komponen'),(.46,.2,'Interaksi LMF\n1024 komponen'),
               (.8,.45,'Concat + alpha × LMF\nEmpat head → empat skor')]
        for x,y,label in boxes:
            ax.text(x,y,label,ha='center',va='center',transform=ax.transAxes,
                    bbox={'boxstyle':'round,pad=.7','fc':'#edf4ef','ec':'#337565'},fontsize=11)
        for target,origin in [((.35,.7),(.25,.7)),((.35,.65),(.25,.25)),((.35,.25),(.25,.65)),
                              ((.35,.2),(.25,.2)),((.66,.5),(.57,.7)),((.66,.4),(.57,.2))]:
            ax.annotate('',xy=target,xytext=origin,xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#337565'})
        ax.set_title(f'S3 Residual LMF | alpha checkpoint = {float(arrays["lmf_alpha"]):.8g}',loc='left')
        save_plot(fig,Path(folder)/'Gambar/Alur_Fusion_S3')

def export_revision_encoding(root, bundle, split, runs):
    folder = Path(root)/"Encoding"; folder.mkdir(parents=True, exist_ok=True)
    vectors = folder/"Vektor_Lengkap"; vectors.mkdir(exist_ok=True)
    indices = encoding_student_indices(bundle, split)
    main, token_rows, predictions, metadata = {}, [], [], {}
    for scenario in SCENARIOS:
        cfg = runs[scenario]["cfg"]
        model = load_final_model(Path(runs[scenario]["folder"])/"refit", cfg, None).eval().requires_grad_(False)
        engine = JointEngine(model, bundle, None, cfg)
        try:
            for ordinal,index in enumerate(indices,1):
                print(f"Encoding {scenario} | soal {ordinal}/10", flush=True)
                arrays, tokens, delta = encoding_capture(model, engine, cfg, index, check_plain=ordinal==1)
                path = vectors/f"{scenario}_Soal_{ordinal:02d}.npz"
                np.savez_compressed(path, **arrays)
                with np.load(path, allow_pickle=False) as stored:
                    if not all(np.array_equal(stored[k],v) for k,v in arrays.items()):
                        raise ValueError("NPZ encoding berubah saat disimpan.")
                for j,(name,_,low,high) in enumerate(TRAITS):
                    main[ordinal,j,scenario] = encoding_vector_text(arrays["head_input_four_traits"][j],name,"fitur sebelum head")
                    value = float(arrays["prediction_normalized"][j]*JOINT_SPAN[j]+JOINT_MIN[j])
                    predictions.append([scenario,ordinal,name,float(bundle.y[index,j]),value,int(category_values([value],low,high)[0])])
                metadata[f"{scenario}_{ordinal}"] = {"file":path.name,"sha256":digest(path),
                    "array_shapes":{k:list(v.shape) for k,v in arrays.items()},
                    "head_input_dim":cfg["head_input_dim"],"whole_forward_delta_first_example":delta,
                    "weights":cfg["inference_weights"],"checkpoint_sha256":digest(Path(runs[scenario]["folder"])/"refit/model_final_refit.pt")}
                for role,data in tokens.items():
                    for window,ids in enumerate(data["input_ids"]):
                        for rank,pos in enumerate(np.flatnonzero(data["attention_mask"][window])):
                            token_rows.append([scenario,ordinal,role,window,int(pos),int(ids[pos]),data["tokens"][window][pos],data["details"][0]["segments"][window][rank]])
                if ordinal==1:
                    figure_encoding_example(folder, scenario, arrays, tokens)
        finally:
            del engine, model
            globals().pop("_FROZEN_BGE_SERVICE", None)
            release()
    main_rows = []
    for ordinal,index in enumerate(indices,1):
        row = bundle.rows[index]
        for j,(name,*_) in enumerate(TRAITS):
            text = (f"Soal {ordinal} | Trait {name}\n\nSOAL\n{row['question']}\n\nKUNCI JAWABAN\n{row['reference']}"
                    f"\n\nJAWABAN SISWA\n{row['raw_text']}")
            main_rows.append([text, main[ordinal,j,"S1"], main[ordinal,j,"S2"], main[ordinal,j,"S3"]])
    guide = pd.DataFrame([
        ["Contoh", "Sepuluh jawaban siswa TEST historis lengkap pertama menurut ID; inspeksi, bukan evaluasi baru."],
        ["Sheet utama", "Empat kolom; empat baris per jawaban, 40 baris data. Vektor lengkap fitur masukan head."],
        ["Baseline", "S1/S2 berbagi satu fitur256 untuk empat head; pengulangan vektor di empat baris disengaja."],
        ["S3", "Fitur fusion1024 per trait; representasi setiap trait dapat berbeda."],
        ["NPZ", "Semua komponen vektor token/hidden/pooling/head disimpan. Tidak dipotong menjadi preview."],
        ["Guru", "Skor guru pembanding laporan, tidak diberikan ke forward."],
        ["Presisi", "Sembilan digit signifikan diperiksa roundtrip identik float32."],
        ["Privasi", "File mengandung teks jawaban asli. Simpan privat."],
    ], columns=["Bagian","Penjelasan"])
    tables = {
        "Teks dan Embedding": pd.DataFrame(main_rows,columns=["Soal, Kunci, dan Jawaban Siswa","Embedding S1","Embedding S2","Embedding S3"]),
        "Cara Baca": guide,
        "Tokenisasi": pd.DataFrame(token_rows,columns=["Skenario","Nomor soal","Encoder","Window","Posisi","Token ID","Token","Segmen"]),
        "Prediksi Contoh": pd.DataFrame(predictions,columns=["Skenario","Nomor soal","Trait","Guru","Prediksi poin","Kategori"]),
        "Metadata": pd.DataFrame([[k,json.dumps(v)] for k,v in metadata.items()],columns=["Contoh","Keterangan"]),
    }
    write_workbook(folder/"Hasil_Encoding.xlsx", tables)
    book = load_workbook(folder/"Hasil_Encoding.xlsx")
    sheet = book["Teks dan Embedding"]
    for column in ["A","B","C","D"]: sheet.column_dimensions[column].width=65
    for row in sheet.iter_rows(min_row=2):
        sheet.row_dimensions[row[0].row].height=150
        for cell in row: cell.alignment=Alignment(wrap_text=True,vertical="top");cell.font=Font(name="Consolas" if cell.column>1 else "Calibri",size=9)
    book.save(folder/"Hasil_Encoding.xlsx");book.close()
    dump(folder/"Metadata.json",{"code":CODE_SHA256,"scope":"INSPEKSI_TEST_HISTORIS","examples":metadata})
    (folder/"Panduan_Membaca.txt").write_text("\n\n".join(guide.iloc[:,0]+"\n"+guide.iloc[:,1]),encoding="utf-8")
    return folder

ENCODING_FOLDER = export_revision_encoding(ROOT, bundle, split, RUNS)
print("Encoding selesai:", ENCODING_FOLDER)
final_archive = package_all_results(ROOT, RESULTS, comparison)
download_final_result(final_archive)