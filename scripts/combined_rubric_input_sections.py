"""Native definitions for scenario-specific encoding of the combined rubric input."""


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
    capacity = maximum - tokenizer.num_special_tokens_to_add(pair=False)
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


def make_joint_model(cfg, rubric_vectors):
    # Rubrik sudah berada dalam teks input; argumen dipertahankan untuk API training.
    if cfg["scenario"] == "S3":
        return FusionJoint(encoder(cfg, "roberta"), cfg)
    if cfg["scenario"] == "S1":
        return SingleEncoderJoint("S1", encoder(cfg, "roberta"), cfg)
    return SingleEncoderJoint("S2", None, cfg)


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
        cfg.update(simple_dropout=0.30, simple_hidden=256)
    else:
        cfg.update(s3_mlp_dropout=0.30)
    return cfg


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
