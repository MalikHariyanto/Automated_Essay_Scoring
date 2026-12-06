"""Explicit rubric paths for S1/RoBERTa, S2/BGE and S3/dual-encoder fusion."""


class RubricSingleEncoderJoint(SingleEncoderJoint):
    # Pertahankan MLP baseline; tambahkan dukungan rubrik untuk empat trait.
    def __init__(self, scenario, roberta, cfg, rubric_vectors=None):
        super().__init__(scenario, roberta, cfg)
        width = 64
        with torch.random.fork_rng(devices=[]):
            if scenario == "S1":
                self.rubric_queries = nn.ModuleList(
                    [nn.Linear(768, width, bias=False) for _ in TRAITS]
                )
                self.rubric_key = nn.Linear(768, width, bias=False)
                self.rubric_readouts = nn.ModuleList(
                    [nn.Linear(768, 1, bias=False) for _ in TRAITS]
                )
            else:
                self.rubric_queries = nn.ModuleList(
                    [nn.Linear(1024, width, bias=False) for _ in TRAITS]
                )
                self.rubric_answer = nn.Linear(cfg["simple_hidden"], width, bias=False)
                self.rubric_readouts = nn.ModuleList(
                    [nn.Linear(width, 1, bias=False) for _ in TRAITS]
                )
            for layer in self.rubric_readouts:
                nn.init.zeros_(layer.weight)
        if scenario == "S1":
            # Token rubrik saja yang disimpan. Vektornya mengikuti bobot RoBERTa saat ini.
            texts = [cfg["rubric_texts"][name] for name, *_ in TRAITS]
            encoded = tokenizer(cfg, "roberta")(
                texts, padding=True, truncation=False, return_tensors="pt"
            )
            if encoded["input_ids"].shape[1] > cfg["roberta_max_length"]:
                raise ValueError("Rubrik melebihi kapasitas RoBERTa; teks tidak dipotong.")
            self.register_buffer("roberta_rubric_ids", encoded["input_ids"].clone())
            self.register_buffer("roberta_rubric_mask", encoded["attention_mask"].clone())
        else:
            if rubric_vectors is None or tuple(rubric_vectors.shape) != (4, 1024):
                raise ValueError("S2 membutuhkan empat vektor rubrik BGE.")
            self.register_buffer("bge_rubric_vectors", rubric_vectors.detach().float().clone())

    def roberta_rubric_features(self):
        encoded = self.roberta(
            input_ids=self.roberta_rubric_ids,
            attention_mask=self.roberta_rubric_mask,
            return_dict=True,
        )
        return encoded.last_hidden_state[:, 0]

    def forward(
        self, windows=None, mapping=None, n_essays=None, bge=None, answer_mask=None, **unused
    ):
        if self.scenario == "S1":
            tokens = self.roberta(**windows, return_dict=True).last_hidden_state
            features = mean_by_essay(tokens[:, 0], mapping, n_essays)
        else:
            features = bge
        # Lima logit dasar: empat trait dan satu subtotal.
        hidden = self.head[0](self.norm(features))
        base = self.head[3](self.head[2](self.head[1](hidden)))
        adjustments = []
        if self.scenario == "S1":
            rubric = self.roberta_rubric_features()
            keys = self.rubric_key(tokens)
            if answer_mask is None or not answer_mask.any(dim=1).all():
                raise ValueError("Attention rubrik S1 membutuhkan mask token jawaban.")
            for i, _ in enumerate(TRAITS):
                query = self.rubric_queries[i](rubric[i])
                logits = (keys.float() * query.float()).sum(-1) / 8
                weights = logits.masked_fill(~answer_mask, float("-inf")).softmax(-1)
                context = (weights.to(tokens.dtype).unsqueeze(-1) * tokens).sum(1)
                context = mean_by_essay(context, mapping, n_essays)
                adjustments.append(self.rubric_readouts[i](context))
        else:
            answer = self.rubric_answer(hidden)
            for i, _ in enumerate(TRAITS):
                query = self.rubric_queries[i](self.bge_rubric_vectors[i])
                supported = answer * torch.tanh(query)
                adjustments.append(self.rubric_readouts[i](supported))
        traits = base[:, :4] + torch.cat(adjustments, dim=1)
        # Head subtotal tetap tersendiri; tidak dipaksa sama dengan jumlah empat trait.
        return torch.cat([traits, base[:, 4:5]], dim=1).sigmoid()


def make_joint_model(cfg, rubric_vectors):
    if cfg["scenario"] == "S3":
        return FusionJoint(encoder(cfg, "roberta"), cfg, rubric_vectors)
    if cfg["scenario"] == "S1":
        # Tidak mengirim atau menyimpan vektor BGE pada model S1.
        return RubricSingleEncoderJoint("S1", encoder(cfg, "roberta"), cfg)
    return RubricSingleEncoderJoint("S2", None, cfg, rubric_vectors)


def scenario_settings_table(shared):
    rows = []
    for scenario in ["S1", "S2", "S3"]:
        cfg = configure_scenario(shared, scenario)
        rows.append(
            {
                "Skenario": scenario,
                "Asal": cfg["parent_recipe"],
                "Encoder rubrik": cfg["rubric_encoder"],
                "Encoder rubrik dilatih": (
                    "RoBERTa" if scenario != "S2" else "Tidak ada (BGE frozen)"
                ),
                "LR encoder": (
                    cfg["encoder_lr"]
                    if scenario == "S1"
                    else cfg["s3_encoder_lr"] if scenario == "S3" else None
                ),
                "LR head": cfg["head_lr"] if scenario != "S3" else cfg["s3_mlp_lr"],
                "LR modul rubrik": cfg["rubric_lr"],
                "Weight decay": cfg["weight_decay"],
                "Warmup ratio": cfg["warmup_ratio"],
                "Dropout head": (
                    cfg["simple_dropout"] if scenario != "S3" else cfg["s3_mlp_dropout"]
                ),
                "Bobot loss subtotal": cfg["total_loss_weight"],
                "Parameter tambahan": cfg["new_parameters"],
                "Dilatih notebook ini": True,
            }
        )
    return pd.DataFrame(rows)


def configure_scenario(shared, scenario):
    cfg = {**shared, "scenario": scenario, "candidate": scenario + "_rubric_fresh"}
    if scenario in ["S1", "S2"]:
        cfg.update(
            encoder_lr=1.640743321580258e-5,
            head_lr=3.345252006826264e-5,
            rubric_lr=3.345252006826264e-5,
            weight_decay=0.03,
            warmup_ratio=0.10,
            simple_dropout=0.30,
            simple_hidden=256,
            total_loss_weight=0.25,
            organization_loss_ratio=1.0,
            dual_rubric=False,
            rubric_encoder="RoBERTa trainable" if scenario == "S1" else "BGE-M3 frozen",
            rubric_query_combination="single_encoder_per_trait",
            roberta_rubric_pooling="last_layer_CLS" if scenario == "S1" else "not_used",
            parent_recipe="E47_Trial60_transfer_plus_" + scenario + "_rubric",
            new_parameters=248832 if scenario == "S1" else 278784,
        )
    else:
        cfg.update(
            dual_rubric=True,
            new_parameters=196608,
            rubric_encoder="RoBERTa trainable + BGE-M3 frozen",
            rubric_query_combination="concat_1792_to_64",
            parent_recipe="E48_dual_rubric_concat",
        )
    return cfg


def save_rubric_representations(cfg, rubric, output, folder):
    # Inspeksi representasi rubrik checkpoint final; tidak mengulang TEST.
    model = load_final_model(Path(output) / "refit", cfg, rubric).eval()
    with torch.no_grad():
        if cfg["scenario"] == "S1":
            r = model.roberta_rubric_features().float()
            vectors = {
                "roberta": r.cpu().numpy(),
                "query": torch.stack([q(r[i]) for i, q in enumerate(model.rubric_queries)])
                .cpu()
                .numpy(),
            }
        elif cfg["scenario"] == "S2":
            b = model.bge_rubric_vectors.float()
            vectors = {
                "bge": b.cpu().numpy(),
                "query": torch.stack([q(b[i]) for i, q in enumerate(model.rubric_queries)])
                .cpu()
                .numpy(),
            }
        else:
            r = (
                model.roberta(
                    input_ids=model.roberta_rubric_ids,
                    attention_mask=model.roberta_rubric_mask,
                    return_dict=True,
                )
                .last_hidden_state[:, 0]
                .float()
            )
            b = model.rubric_vectors.float()
            together = torch.cat([b, r], dim=1)
            vectors = {
                "roberta": r.cpu().numpy(),
                "bge": b.cpu().numpy(),
                "concatenated": together.cpu().numpy(),
                "query": torch.stack(
                    [q(together[i]) for i, q in enumerate(model.head.rubric_queries)]
                )
                .cpu()
                .numpy(),
            }
    np.savez_compressed(Path(folder) / "rubric_representations_final.npz", **vectors)
    dump(
        Path(folder) / "rubric_representations_final.json",
        {
            "scope": "final EMA; not OOF, not proof of semantic quality",
            "scenario": cfg["scenario"],
            "rubric_encoder": cfg["rubric_encoder"],
            "model_sha256": digest(Path(output) / "refit" / "model_final_refit.pt"),
            "vectors_sha256": digest(Path(folder) / "rubric_representations_final.npz"),
        },
    )
    del model
    release()


def predict_answer(question, reference, answer, cfg, rubric, output):
    if not all(isinstance(t, str) and t.strip() for t in [question, reference, answer]):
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
    # S1 tidak memanggil BGE, termasuk ketika melakukan prediksi baru.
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
