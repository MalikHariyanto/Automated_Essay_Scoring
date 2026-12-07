# Jalankan pada runtime notebook AES yang mengalami error template tokenizer.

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

SHARED_CONFIG["window_template_fix"] = "actual_special_tokens_v1"
cfg_S1 = configure_scenario(SHARED_CONFIG, "S1")
print("Model:", cfg_S1["roberta"]["checkpoint"])

# Periksa semua jawaban sebelum mulai training GPU.
_s1_tok = tokenizer(cfg_S1, "roberta")
_s1_maximum = 0
for _s1_number, _s1_row in enumerate(bundle.rows, 1):
    _s1_windows, _s1_detail = pair_content_windows(
        _s1_row["text"], (_s1_row["question"], _s1_row["reference"]),
        _s1_tok, cfg_S1["roberta_max_length"], cfg_S1["roberta_overlap"], cfg_S1,
    )
    _s1_maximum = max(_s1_maximum, max(len(w["input_ids"]) for w in _s1_windows))
    if _s1_number % 500 == 0 or _s1_number == len(bundle.rows):
        print(f"Cek window: {_s1_number}/{len(bundle.rows)} jawaban; maksimum {_s1_maximum} token")
del _s1_tok, _s1_windows, _s1_detail
release()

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