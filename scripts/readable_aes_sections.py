"""Tabel hasil yang mudah dibaca dan satu paket unduhan untuk penelitian AES."""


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


def selection_score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] < 4:
        raise ValueError("Pemilihan epoch memerlukan empat prediksi trait.")
    error = (actual[:, :4] - predicted[:, :4]) / SCORE_SPAN
    return float(np.sqrt(np.mean(error**2)))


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


def validate_rubric_categories(texts):
    for name, _, low, high in TRAITS:
        categories = {int(v) for v in re.findall(r"Skor\s+(\d+)\s*:", texts[name])}
        if categories != set(range(low, high + 1)):
            raise ValueError("Kategori model tidak sesuai rubrik resmi: " + name)
    print("Kategori rubrik: Isi 0–4; Organisasi, Kebahasaan dan Mekanik 0–2.")
    print("Skor nol diterima seperti kategori lain; tidak dihapus atau diganti.")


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


def joint_loss(prediction, targets, raw, cfg, org_weights):
    if prediction.shape != targets.shape or prediction.shape[1] != 5:
        raise ValueError("Prediksi dan target harus [batch,5].")
    squared = (prediction.float() - targets).square()
    trait_loss = squared[:, :4].mean()
    total_loss = squared[:, 4].mean()
    weight = cfg["total_loss_weight"]
    return (trait_loss + weight * total_loss) / (1 + weight), trait_loss, total_loss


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


def download_final_result(path):
    from google.colab import files

    path = Path(path)
    if not path.is_file() or path.suffix != ".zip":
        raise ValueError("Paket ZIP belum tersedia.")
    print("Mengunduh satu paket lengkap:", path.name)
    files.download(str(path))
