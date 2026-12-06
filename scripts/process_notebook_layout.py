"""Group native notebook cells by learning process without changing model operations."""

import ast
import re
import black


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code_cell(text):
    text = black.format_str(text, mode=black.Mode(line_length=100)).rstrip()
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(True),
        "execution_count": None,
        "outputs": [],
    }


def definition_map(cells):
    result = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    result[node.name] = ast.dump(node, include_attributes=False)
    return result


def st3_process_layout(cells):
    """One executable cell per real process; definitions stay visible in their own section."""
    before = definition_map(cells)
    functions = {}
    globals_ = []
    actions = {}
    setup = None
    stage = ""
    reference = ""
    reconstruct = ""
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            stage = source.splitlines()[0]
            if stage.startswith("## Referensi"):
                reference = source
            continue
        if "# Setup text-only" in source:
            setup = source
            continue
        if stage.startswith("## 2."):
            for node in ast.parse(source).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    functions[node.name] = ast.unparse(node)
                elif isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == "RECONSTRUCT_AES_Dual_Rubrik" for t in node.targets
                ):
                    reconstruct = ast.unparse(node)
                else:
                    globals_.append(ast.unparse(node))
        else:
            actions.setdefault(stage, []).append(source)
    assert setup and reconstruct
    result = []
    title = "".join(cells[0]["source"]).splitlines()[0]
    sigmoid = "Sigmoid" in title
    result.append(
        markdown(
            title
            + """

| Skenario | Model | Output |
|---|---|---|
| S1 | RoBERTa fine-tuned + rubrik RoBERTa frozen | satu subtotal |
| S2 | BGE frozen + projection dan conditioning rubrik | satu subtotal |
| S3 | RoBERTa768 + BGE projected256; dual rubrik concat1792 | satu subtotal |

Jalankan section berurutan. **Satu cell = satu proses**, bukan satu fungsi/import.
Setiap skenario menjalankan5CV → refit → TEST; laporan langsung dibuat di section skenario itu.
Dua input otomatis GitHub;2690sumber termasuk2nol tetap utuh,2688aktif setelah validasi.
"""
            + (
                "\nOutput S1/S2/S3 memakai sigmoid0–1, kemudian dikembalikan ke subtotal0–10.\n"
                if sigmoid
                else "\nVersi historis linear: output belum dibatasi sigmoid; prediksi di luar rentang dicatat utuh.\n"
            )
        )
    )

    def section(title, names=(), body="", note=""):
        result.append(markdown("## " + title + "\n\n" + note))
        sources = [functions.pop(name) for name in names]
        if body:
            sources.append(body)
        result.append(code_cell("\n\n".join(sources)))

    section(
        "01 · Setup pustaka",
        body=setup,
        note="Pustaka training diperiksa di sini. Widget unduhan bersifat opsional dan tidak memblokir setup.",
    )
    section(
        "02 · Import dan hyperparameter",
        body="\n\n".join(globals_),
        note="Semua import dan konfigurasi dikumpulkan dalam satu cell. Ubah konfigurasi sebelum proses berikutnya.",
    )
    section(
        "03 · Ambil dataset/rubrik dan validasi label",
        [
            "digest",
            "identity",
            "dump",
            "clean",
            "Bundle",
            "download_inputs",
            "read_data",
            "read_rubric",
        ],
        """ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
print('Sumber:',bundle.summary['before'],'| Aktif:',len(bundle.rows),'| Pending:',len(bundle.summary['excluded']))
""",
        "Dua file otomatis dari GitHub. Dua label nol dipisahkan oleh kode; file sumber tidak dihapus atau diubah.",
    )
    section(
        "04 · Split development, TEST, dan lima fold",
        ["make_split"],
        """split=make_split(bundle,CFG)
if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split tidak cocok dengan acuan ST3.')
print('Development:',len(split['development']),'| TEST:',len(split['test']))
print('VALIDATION tiap fold:',[len(part['validation']) for part in split['folds']])
""",
        "Kelompok siswa/duplikat dipisahkan agar tidak bocor antarpartisi. TEST tidak memilih epoch atau konfigurasi.",
    )
    section(
        "05 · Tokenisasi, window, dan pemeriksaan input",
        [
            "content_windows",
            "mean_by_essay",
            "context_token_ids",
            "reference_context_positions",
            "pair_content_windows",
            "pair_batch_windows",
            "answer_token_mask",
            "check_answer_pool_inputs",
            "reference_token_mask",
            "device_name",
            "release",
            "tokenizer",
            "preflight",
        ],
        """tokens={role:tokenizer(CFG,role) for role in ['roberta','bge']}
coverage=preflight(bundle,CFG,tokens)
""",
        "Soal+kunci menjadi konteks, kemudian jawaban siswa. Pemeriksaan menolak konteks terpotong atau token jawaban tidak tercakup.",
    )
    section(
        "06 · Ekstraksi fitur BGE dan persiapan rubrik",
        ["encoder", "prepare_features", "prepare_roberta_rubric"],
        """bge,rubric_bge,bge_coverage=prepare_features(bundle,rubric_text,CFG,ROOT,tokens['bge'])
rubric_roberta=prepare_roberta_rubric(rubric_text,CFG,ROOT,tokens['roberta'])
# Token rubrik S3 disimpan; vektor RoBERTa dihitung ulang saat training.
rubric_windows,rubric_info=content_windows(rubric_text,tokens['roberta'],CFG['roberta_max_length'],CFG['roberta_overlap'])
rubric_tokens=tokens['roberta'].pad(rubric_windows,return_tensors='pt')
CFG.update(rubric_roberta_ids=rubric_tokens['input_ids'].tolist(),rubric_roberta_mask=rubric_tokens['attention_mask'].tolist())
print('Vektor BGE:',tuple(bge.shape),'| Rubrik BGE:',tuple(rubric_bge.shape))
""",
        "BGE frozen diproses sekali dan dicache. Rubrik S1 memakai RoBERTa frozen; rubrik S3 memakai encoder trainable yang sama dengan esai.",
    )
    section(
        "07 · Arsitektur S1, S2, dan S3",
        [
            "AnswerBiGRUAttention",
            "AnswerBiGRUCoAttentionMeanPool",
            "ScalarMix",
            "SingleScoreModel",
            "Engine",
        ],
        note="Seluruh class model dikumpulkan di sini. S1 memakai RoBERTa; S2 BGE; S3 concat fitur esai dan dua representasi rubrik. Cell ini mendefinisikan model, belum melatihnya.",
    )
    section(
        "08 · Empat metrik dan format prediksi",
        [
            "gwet_ac2",
            "metrics",
            "ordinal_copy",
            "score_metrics",
            "displayed_metrics",
            "prediction_rows",
            "print_stage_summary",
            "cv_metric_summary",
            "print_cv_summary",
        ],
        note="Hanya RMSE/Pearson/QWK/Gwet AC2. RMSE tampil dari skor dibagi10; koefisien lain asli. TRAIN online, TRAIN final, OOF, TEST dibedakan.",
    )
    section(
        "09 · Mekanisme training satu fold atau refit",
        ["seed_everything", "optimizer_groups", "make_model", "log_epoch", "fit"],
        note="AdamW, MSE, warmup, backward, clipping dan early stopping berada dalam satu cell. Horizon scheduler tetap maksimum CV; refit berhenti pada epoch keputusan CV.",
    )
    section(
        "10 · Alur CV → refit → TEST dan pemeriksaan hasil",
        ["validate_report", "run_training"],
        note="Definisi alur untuk satu skenario. Pemanggilan training ada pada section S1/S2/S3 di bawah; hasil selesai dapat direuse jika kontrak cocok.",
    )
    section(
        "11 · Penyusunan Excel dan grafik penelitian",
        [
            "table_rows",
            "save_rubric_vectors",
            "history_chart",
            "workbook_save",
            "export_scenario",
            "export_comparison",
        ],
        body="reports={}\nrun_dirs={}\narchives={}",
        note="Fungsi laporan mengambil prediksi tersimpan; tidak mengulang TEST. Laporan setiap skenario dibuat segera setelah skenario tersebut selesai.",
    )
    for number, scenario in enumerate(["S1", "S2", "S3"], 12):
        stage = next(key for key in actions if key.startswith("## ") and f". {scenario} —" in key)
        stage_report = f"### {scenario} — Laporan"
        body = "\n\n".join(actions.pop(stage) + actions.pop(stage_report))
        section(
            f"{number:02d} · Jalankan {scenario}: CV, refit, TEST, laporan",
            body=body,
            note="Jalankan cell ini untuk skenario tersebut. Output epoch, ringkasan fold, OOF, TEST, TRAIN final dan file Excel muncul di bagian ini.",
        )
    packaging = next(key for key in actions if key.startswith("## 8."))
    section(
        "15 · Perbandingan dan download laporan/bobot",
        ["package_final_results", "download_final_result"],
        body=reconstruct + "\n\n" + "\n\n".join(actions.pop(packaging)),
        note="ZIP laporan mandiri terpisah dari bobot,≤30MB. Satu laporan otomatis; file lain dipilih satu per satu atau diunduh dari panel Files.",
    )
    prediction = next(key for key in actions if key.startswith("## 9."))
    section(
        "16 · Prediksi jawaban baru",
        ["predict_new"],
        body="\n\n".join(actions.pop(prediction)),
        note="Opsional. Isi soal, kunci, jawaban; tidak perlu skor guru dan tidak menjalankan training ulang.",
    )
    result.append(markdown(reference))
    # These old runtime cells were explicitly separated above, preserving their operations.
    assert all(key.startswith(("## 3.", "## 4.")) for key in actions), actions.keys()
    assert not functions, functions.keys()
    assert definition_map(result) == before, "A function/model changed during layout"
    return result


def multi_process_layout(cells):
    """Keep each preparation/training/reporting process in a single executable cell."""
    before = definition_map(cells)
    groups = {}
    current = None
    intro = cells[0]
    references = None
    relocate = {
        "load_final_model": "7",
        "evaluate_saved_model": "7",
        "joint_optimizer_groups": "7",
        "configure_scenario": "13",
        "comparison_reports": "17",
        "predict_answer": "18",
        "package_final_results": "17",
        "download_final_result": "17",
    }
    for cell in cells:
        source = "".join(cell["source"]).strip()
        if cell["cell_type"] == "markdown":
            match = re.match(r"## (\d+)\.", source)
            if match:
                current = match[1]
            if current == "19":
                references = source
            continue
        for node in ast.parse(source).body:
            target = relocate.get(getattr(node, "name", ""), current)
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "RECONSTRUCT_AES_Dual_Rubrik" for t in node.targets
            ):
                target = "17"
            groups.setdefault(target, []).append(ast.unparse(node))
    titles = [
        (
            "1",
            "Setup pustaka, import, dan hyperparameter",
            "Import dan konfigurasi dikumpulkan; bukan satu cell untuk setiap import.",
        ),
        (
            "2",
            "Input GitHub dan validasi label",
            "Dua file otomatis, lalu validasi label. Dataset sumber termasuk dua nol tetap utuh.",
        ),
        (
            "3",
            "Split development, TEST, dan lima fold",
            "Partisi siswa/duplikat sama untuk ketiga skenario. TEST tidak memilih konfigurasi.",
        ),
        (
            "4",
            "Tokenisasi RoBERTa dan penyusunan window",
            "Definisi tokenisasi dan pemanggilan contoh input berada di bagian yang sama.",
        ),
        (
            "5",
            "Ekstraksi fitur BGE dan empat rubrik",
            "BGE frozen dicache; empat teks rubrik tetap dibedakan berdasarkan aspek.",
        ),
        (
            "6",
            "Arsitektur S1, S2, dan S3",
            "Seluruh class model di satu cell. S1/S2 baseline satu encoder; S3 dual rubrik dan concat.",
        ),
        (
            "7",
            "Loss, optimizer, EMA, training, dan evaluasi",
            "Mekanisme training bersama didefinisikan sekali. Training benar-benar dipanggil di section masing-masing skenario.",
        ),
        (
            "10",
            "Penyusunan Excel dan grafik penelitian",
            "Definisi laporan bersama. File hasil langsung dibuat setelah skenario terkait selesai, tanpa TEST ulang.",
        ),
        (
            "13",
            "Siapkan konfigurasi dan tempat hasil tiga skenario",
            "Konfigurasi transfer S1/S2 dan resep S3 dijelaskan terpisah; tidak ada HPO baru.",
        ),
        (
            "14",
            "Jalankan S1: CV → refit → TEST → laporan",
            "Pemanggilan dan output S1 berada dalam satu cell, dari CV hingga laporan.",
        ),
        (
            "15",
            "Jalankan S2: CV → refit → TEST → laporan",
            "Pemanggilan dan output S2 berada dalam satu cell, dari CV hingga laporan.",
        ),
        (
            "16",
            "Jalankan S3: CV → refit → TEST → laporan",
            "Pemanggilan dan output S3 berada dalam satu cell, dari CV hingga laporan.",
        ),
        (
            "17",
            "Perbandingan dan download laporan/bobot",
            "Fungsi pengemasan, pemanggilan ekspor, dan tombol download berada dalam satu section.",
        ),
        (
            "18",
            "Prediksi jawaban baru",
            "Isi soal, kunci, dan jawaban. Tidak membutuhkan skor guru atau mengulang training.",
        ),
    ]
    result = [intro]
    for number, (key, title, note) in enumerate(titles, 1):
        result.append(markdown(f"## {number:02d} · {title}\n\n{note}"))
        result.append(code_cell("\n\n".join(groups.pop(key))))
    assert not any(groups.values()), groups.keys()
    if references:
        result.append(markdown(re.sub(r"^## 19\.", "## Referensi —", references, count=1)))
    assert definition_map(result) == before, "A function/model changed during layout"
    return result
