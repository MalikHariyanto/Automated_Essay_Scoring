"""Visible notebook sections for ST3 single-score dual-rubric comparison."""


def log_epoch(scenario, stage, epoch, epochs, row, best_epoch, wait, cfg):
    # Loss memakai target 0–1; RMSE ditampilkan pada skala yang sama.
    line = (
        f"{scenario} | {stage} | epoch {epoch}/{epochs} | "
        f'loss {row["train_online_MSE_normalized"]:.5f} | '
        f'RMSE TRAIN {row["train_online_RMSE_equivalent_raw"]/10:.4f}'
    )
    if "validation" in row:
        line += (
            f' | RMSE VALIDATION {row["validation"]["RMSE"]/10:.4f}'
            f' | best epoch {best_epoch} | early stopping {wait}/{cfg["patience"]}'
        )
    print(line, flush=True)


def score_metrics(y, p, cfg):
    # Simpan RMSE internal dalam poin untuk mempertahankan operasi training ST3.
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
        f'Benar kategori: {values["exact_rounded"]}/{values["n"]} '
        f'({values["exact_rounded_fraction"]:.1%})'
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
    # Cek hasil tersimpan sebelum menerima cache atau membuat laporan.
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
                or row["teacher_normalized"] != row["teacher_subtotal"] / 10
                or row["prediction_normalized"] != row["prediction_raw"] / 10
                or row["absolute_error_raw"] != abs(row["teacher_subtotal"] - row["prediction_raw"])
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
            or fold["training"]["best_epoch"]
            != min(history, key=lambda r: r["validation"]["RMSE"])["epoch"]
            or [r["epoch"] for r in history] != list(range(1, len(history) + 1))
        ):
            raise ValueError("Fold, history, atau checkpoint terbaik berubah.")
        rows = fold["predictions"]
        expected = {bundle.rows[i]["row_id"] for i in part["validation"]}
        if (
            len(rows) != len(expected)
            or {r["row_id"] for r in rows} != expected
            or any(r != lookup[r["row_id"]] for r in rows)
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
        or digest(Path(root) / "model_final_refit.pt") != report["refit"]["weights_sha256"]
    ):
        raise ValueError("Epoch, horizon refit, atau bobot tidak cocok.")
    return True


def save_rubric_vectors(cfg, root):
    # Inspeksi bobot final; tidak mengulang prediksi TEST.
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
    # Susun laporan hanya dari prediksi yang sudah dikunci.
    root = Path(root)
    validate_report(report, bundle, split, cfg, root)
    summary, counts, predictions, history = [], [], [], []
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
        stage = f'CV {fold["fold"]}' if "fold" in fold else "REFIT"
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
        {**r, "stage": "EXCLUDED_PENDING_ZERO"} for r in bundle.summary.get("excluded", [])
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
    # Manifest mencatat hash laporan asli. Bobot dikemas terpisah oleh helper berikutnya.
    files = [
        p
        for p in root.iterdir()
        if p.is_file()
        and p.suffix in [".xlsx", ".json", ".npz", ".svg"]
        and p.name != "manifest.json"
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
    # Tiap panel membedakan TRAIN online dan VALIDATION pada fold yang sama.
    stages = [(f'CV {f["fold"]}', f["training"]["history"]) for f in report["folds"]]
    stages.append(("REFIT", report["refit"]["training"]["history"]))
    width, height = 960, 240 * len(stages)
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
            f'<text x="55" y="{top+24}">{report["cfg"]["scenario"]} — {title} | RMSE skor/10 | TRAIN online hijau, VALIDATION jingga</text>'
        )
        parts.append(f'<path d="M55,{top+40}V{top+195}H920" stroke="#9fb3a7" fill="none"/>')
        for label, series, color in [
            ("TRAIN", values, "#447b67"),
            ("VALIDATION", validation, "#ba8257"),
        ]:
            if not series:
                continue
            points = " ".join(
                f"{55+i*865/max(1,len(history)-1):.2f},{top+195-value/ymax*145:.2f}"
                for i, value in enumerate(series)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            for i, value in enumerate(series):
                parts.append(
                    f'<circle cx="{55+i*865/max(1,len(history)-1):.2f}" cy="{top+195-value/ymax*145:.2f}" r="3" fill="{color}"><title>{label} epoch{i+1}: {value:.6f}</title></circle>'
                )
        parts.append(
            f'<text x="55" y="{top+218}">Epoch1</text><text x="835" y="{top+218}">Epoch{len(history)}</text>'
        )
        parts.append(
            f'<text x="8" y="{top+55}">{ymax:.2f}</text><text x="20" y="{top+195}">0</text>'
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
                    value = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", value)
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
    rows, cv = [], []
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
    # Tidak memerlukan skor guru dan tidak menjalankan CV/refit lagi.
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
    # Gunakan widget bawaan bila tersedia; training tidak bergantung padanya.
    from google.colab import files

    paths = [Path(path) for path in paths]
    for path in paths:
        print(path.name, round(path.stat().st_size / 1_000_000, 2), "MB", str(path))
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
    # Satu laporan otomatis, tanpa antrean banyak unduhan.
    report = next((p for p in paths if "_Report_" in p.name), None)
    if report is not None:
        files.download(str(report))
