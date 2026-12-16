"""Native notebook definitions. The builder supplies imports and unchanged Kode2 helpers."""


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


def make_joint_model(cfg, rubric_vectors):
    backbone = None if cfg["scenario"] == "S2" else encoder(cfg, "roberta")
    if cfg["scenario"] in ("S1", "S2"):
        return Baseline256Model(backbone, cfg)
    return CommonAttentionModel(backbone, cfg)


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


def parameter_report(model, cfg):
    return pd.DataFrame([
        {"Parameter": name, "Shape": str(list(p.shape)), "Jumlah": p.numel(), "Dilatih": p.requires_grad}
        for name, p in model.named_parameters()
    ])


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
