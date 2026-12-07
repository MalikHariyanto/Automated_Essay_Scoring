"""Empat trait linear: concat atau residual LMF, tanpa teks rubrik di encoder."""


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


def make_joint_model(cfg, rubric_vectors):
    backbone = None if cfg["scenario"] == "S2" else encoder(cfg, "roberta")
    return CommonAttentionModel(backbone, cfg)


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


def raw_joint_targets(bundle, indices):
    return bundle.y[np.asarray(indices, dtype=int)].astype(np.float32)


def joint_loss(prediction, targets, raw, cfg, org_weights):
    if (
        prediction.shape != targets.shape
        or prediction.ndim != 2
        or prediction.shape[1] != 4
    ):
        raise ValueError("Prediksi dan target harus [batch,4].")
    loss = (prediction.float() - targets).square().mean()
    return loss, loss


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


def save_checkpoint_atomic(payload, path):
    """Marker selesai baru ditulis setelah bobot dan prediksi fit tersimpan."""
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(payload, pending)
    pending.replace(path)
